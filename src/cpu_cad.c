// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/cad.h>

#pragma clang fp contract(off)

#define HIDDEN __attribute__((visibility("hidden")))

#define CAD_ST_RANGE 1u
#define CAD_ST_NONFIN 2u
#define CAD_ST_MEM 4u
#define CAD_TESS_PROBE 9u
#define CAD_SLAB_EPS 1.0e-5f

// ---------------------------------------------------------------------------
// Verified complement-consistent 256-case Marching Cubes tables
// ---------------------------------------------------------------------------
// Corners: c = ix | (iy << 1) | (iz << 2)
// Edges: X = 0..3, Y = 4..7, Z = 8..11
static const uint8_t k_mc_tri_count[256] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 2,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3,
    2, 3, 3, 2, 3, 4, 4, 3, 3, 4, 4, 3, 4, 5, 5, 2,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3,
    2, 3, 3, 4, 3, 2, 4, 3, 3, 4, 4, 5, 4, 3, 5, 2,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 4,
    3, 4, 4, 3, 4, 3, 5, 2, 4, 5, 5, 4, 5, 4, 2, 1,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 3,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 4,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 2, 3, 4, 5, 3, 2,
    3, 4, 4, 3, 4, 5, 5, 4, 4, 5, 3, 2, 5, 2, 4, 1,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 2, 3, 3, 2,
    3, 4, 4, 5, 4, 3, 5, 4, 4, 5, 5, 2, 3, 2, 4, 1,
    3, 4, 4, 5, 4, 5, 5, 2, 4, 5, 3, 4, 3, 4, 2, 1,
    2, 3, 3, 2, 3, 2, 4, 1, 3, 4, 2, 1, 2, 1, 1, 0
};

static const uint8_t k_mc_tri_table[256][15] = {
    {255,255,255,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,255,255,255,255,255,255,255,255,255,255,255,255},
    {  4,  8,  5,  8,  9,  5,255,255,255,255,255,255,255,255,255},
    {  1, 10,  4,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  1,  8,  1, 10,  8,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,  1, 10,  4,255,255,255,255,255,255,255,255,255},
    {  1,  8,  5,  1, 10,  8,  8,  9,  5,255,255,255,255,255,255},
    {  1,  5, 11,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5, 11,255,255,255,255,255,255,255,255,255},
    {  0,  9,  1,  9, 11,  1,255,255,255,255,255,255,255,255,255},
    {  1,  9, 11,  1,  4,  9,  4,  8,  9,255,255,255,255,255,255},
    {  4,  5, 10,  5, 11, 10,255,255,255,255,255,255,255,255,255},
    {  0, 10,  8,  0,  5, 10,  5, 11, 10,255,255,255,255,255,255},
    {  0, 11,  4,  0,  9, 11, 11, 10,  4,255,255,255,255,255,255},
    {  8,  9, 10,  9, 11, 10,255,255,255,255,255,255,255,255,255},
    {  2,  8,  6,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  2,  4,  6,  2,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,  2,  8,  6,255,255,255,255,255,255,255,255,255},
    {  2,  4,  6,  2,  9,  4,  9,  5,  4,255,255,255,255,255,255},
    {  1, 10,  4,  2,  8,  6,255,255,255,255,255,255,255,255,255},
    {  0,  6,  2,  0, 10,  6,  0,  1, 10,255,255,255,255,255,255},
    {  0,  9,  5,  1, 10,  4,  2,  8,  6,255,255,255,255,255,255},
    {  1, 10,  5, 10,  6,  5,  6,  2,  5,  2,  9,  5,255,255,255},
    {  1,  5, 11,  2,  8,  6,255,255,255,255,255,255,255,255,255},
    {  0,  4,  2,  4,  6,  2,  1,  5, 11,255,255,255,255,255,255},
    {  0,  9,  1,  9, 11,  1,  2,  8,  6,255,255,255,255,255,255},
    {  1,  6, 11,  1,  4,  6,  6,  2, 11,  2,  9, 11,255,255,255},
    {  2,  8,  6,  4,  5, 10,  5, 11, 10,255,255,255,255,255,255},
    {  0,  5,  2,  5, 11,  2, 11,  6,  2, 11, 10,  6,255,255,255},
    {  0, 11,  4,  0,  9, 11, 11, 10,  4,  2,  8,  6,255,255,255},
    {  2, 11,  6,  2,  9, 11, 11, 10,  6,255,255,255,255,255,255},
    {  2,  7,  9,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  2,  7,  9,255,255,255,255,255,255,255,255,255},
    {  0,  2,  5,  2,  7,  5,255,255,255,255,255,255,255,255,255},
    {  2,  5,  8,  2,  7,  5,  5,  4,  8,255,255,255,255,255,255},
    {  1, 10,  4,  2,  7,  9,255,255,255,255,255,255,255,255,255},
    {  0,  1,  8,  1, 10,  8,  2,  7,  9,255,255,255,255,255,255},
    {  0,  2,  5,  2,  7,  5,  1, 10,  4,255,255,255,255,255,255},
    {  1,  8,  5,  1, 10,  8,  8,  2,  5,  2,  7,  5,255,255,255},
    {  1,  5, 11,  2,  7,  9,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5, 11,  2,  7,  9,255,255,255,255,255,255},
    {  0, 11,  1,  0,  7, 11,  0,  2,  7,255,255,255,255,255,255},
    {  1,  4, 11,  4,  8, 11,  8,  2, 11,  2,  7, 11,255,255,255},
    {  2,  7,  9,  4,  5, 10,  5, 11, 10,255,255,255,255,255,255},
    {  0, 10,  8,  0,  5, 10,  5, 11, 10,  2,  7,  9,255,255,255},
    {  0,  2,  4,  2, 10,  4,  2,  7, 10,  7, 11, 10,255,255,255},
    {  2, 10,  8,  2,  7, 10,  7, 11, 10,255,255,255,255,255,255},
    {  6,  7,  8,  7,  9,  8,255,255,255,255,255,255,255,255,255},
    {  0,  6,  9,  0,  4,  6,  6,  7,  9,255,255,255,255,255,255},
    {  0,  7,  5,  0,  8,  7,  8,  6,  7,255,255,255,255,255,255},
    {  4,  6,  5,  6,  7,  5,255,255,255,255,255,255,255,255,255},
    {  1, 10,  4,  6,  7,  8,  7,  9,  8,255,255,255,255,255,255},
    {  0,  1,  9,  1,  7,  9,  1, 10,  7, 10,  6,  7,255,255,255},
    {  0,  7,  5,  0,  8,  7,  8,  6,  7,  1, 10,  4,255,255,255},
    {  1,  7,  5,  1, 10,  7, 10,  6,  7,255,255,255,255,255,255},
    {  1,  5, 11,  6,  7,  8,  7,  9,  8,255,255,255,255,255,255},
    {  0,  6,  9,  0,  4,  6,  6,  7,  9,  1,  5, 11,255,255,255},
    {  0,  8,  1,  8,  6,  1,  6, 11,  1,  6,  7, 11,255,255,255},
    {  1,  6, 11,  1,  4,  6,  6,  7, 11,255,255,255,255,255,255},
    {  4,  5, 10,  5, 11, 10,  6,  7,  8,  7,  9,  8,255,255,255},
    {  0, 11,  9,  0,  5, 11, 11,  7,  9, 11, 10,  7, 10,  6,  7},
    {  0,  6,  4,  0,  8,  6,  6, 10,  4,  6,  7, 10,  7, 11, 10},
    {  6,  7, 10,  7, 11, 10,255,255,255,255,255,255,255,255,255},
    {  3,  6, 10,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  3,  6, 10,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,  3,  6, 10,255,255,255,255,255,255,255,255,255},
    {  3,  6, 10,  4,  8,  5,  8,  9,  5,255,255,255,255,255,255},
    {  1,  3,  4,  3,  6,  4,255,255,255,255,255,255,255,255,255},
    {  0,  1,  8,  1,  6,  8,  1,  3,  6,255,255,255,255,255,255},
    {  0,  9,  5,  1,  3,  4,  3,  6,  4,255,255,255,255,255,255},
    {  1,  3,  5,  3,  9,  5,  3,  6,  9,  6,  8,  9,255,255,255},
    {  1,  5, 11,  3,  6, 10,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5, 11,  3,  6, 10,255,255,255,255,255,255},
    {  0,  9,  1,  9, 11,  1,  3,  6, 10,255,255,255,255,255,255},
    {  1,  9, 11,  1,  4,  9,  4,  8,  9,  3,  6, 10,255,255,255},
    {  3,  4, 11,  3,  6,  4,  4,  5, 11,255,255,255,255,255,255},
    {  0,  5,  8,  5, 11,  8, 11,  3,  8,  3,  6,  8,255,255,255},
    {  0, 11,  4,  0,  9, 11, 11,  3,  4,  3,  6,  4,255,255,255},
    {  3,  9, 11,  3,  6,  9,  6,  8,  9,255,255,255,255,255,255},
    {  2,  8,  3,  8, 10,  3,255,255,255,255,255,255,255,255,255},
    {  0,  4,  2,  4, 10,  2, 10,  3,  2,255,255,255,255,255,255},
    {  0,  9,  5,  2,  8,  3,  8, 10,  3,255,255,255,255,255,255},
    {  2,  9,  3,  9,  5,  3,  5, 10,  3,  5,  4, 10,255,255,255},
    {  1,  3,  4,  3,  8,  4,  3,  2,  8,255,255,255,255,255,255},
    {  0,  1,  2,  1,  3,  2,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,  1,  3,  4,  3,  8,  4,  3,  2,  8,255,255,255},
    {  1,  3,  5,  3,  9,  5,  3,  2,  9,255,255,255,255,255,255},
    {  1,  5, 11,  2,  8,  3,  8, 10,  3,255,255,255,255,255,255},
    {  0,  4,  2,  4, 10,  2, 10,  3,  2,  1,  5, 11,255,255,255},
    {  0,  9,  1,  9, 11,  1,  2,  8,  3,  8, 10,  3,255,255,255},
    {  1,  4, 11,  4, 10, 11, 10,  3, 11,  3,  2, 11,  2,  9, 11},
    {  2,  8,  3,  8,  4,  3,  4, 11,  3,  4,  5, 11,255,255,255},
    {  0,  5,  2,  5, 11,  2, 11,  3,  2,255,255,255,255,255,255},
    {  0,  9,  4,  9,  8,  4,  9,  2,  8,  9, 11,  2, 11,  3,  2},
    {  2,  9,  3,  9, 11,  3,255,255,255,255,255,255,255,255,255},
    {  2,  7,  9,  3,  6, 10,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  2,  7,  9,  3,  6, 10,255,255,255,255,255,255},
    {  0,  2,  5,  2,  7,  5,  3,  6, 10,255,255,255,255,255,255},
    {  2,  5,  8,  2,  7,  5,  5,  4,  8,  3,  6, 10,255,255,255},
    {  1,  3,  4,  3,  6,  4,  2,  7,  9,255,255,255,255,255,255},
    {  0,  1,  8,  1,  6,  8,  1,  3,  6,  2,  7,  9,255,255,255},
    {  0,  2,  5,  2,  7,  5,  1,  3,  4,  3,  6,  4,255,255,255},
    {  1,  3,  5,  3,  7,  5,  3,  6,  7,  6,  8,  7,  8,  2,  7},
    {  1,  5, 11,  2,  7,  9,  3,  6, 10,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5, 11,  2,  7,  9,  3,  6, 10,255,255,255},
    {  0, 11,  1,  0,  7, 11,  0,  2,  7,  3,  6, 10,255,255,255},
    {  1,  4, 11,  4,  8, 11,  8,  2, 11,  2,  7, 11,  3,  6, 10},
    {  2,  7,  9,  3,  4, 11,  3,  6,  4,  4,  5, 11,255,255,255},
    {  0,  5,  8,  5, 11,  8, 11,  3,  8,  3,  6,  8,  2,  7,  9},
    {  0,  2,  4,  2,  6,  4,  2,  7,  6,  7, 11,  6, 11,  3,  6},
    {  2,  6,  8,  2,  7,  6,  7,  3,  6,  7, 11,  3,255,255,255},
    {  3,  8, 10,  3,  7,  8,  7,  9,  8,255,255,255,255,255,255},
    {  0,  4,  9,  4, 10,  9, 10,  3,  9,  3,  7,  9,255,255,255},
    {  0, 10,  5,  0,  8, 10, 10,  3,  5,  3,  7,  5,255,255,255},
    {  3,  5, 10,  3,  7,  5,  5,  4, 10,255,255,255,255,255,255},
    {  1,  3,  4,  3,  8,  4,  3,  7,  8,  7,  9,  8,255,255,255},
    {  0,  1,  9,  1,  7,  9,  1,  3,  7,255,255,255,255,255,255},
    {  0,  8,  5,  8,  4,  5,  4,  1,  5,  1,  3,  5,  3,  7,  5},
    {  1,  3,  5,  3,  7,  5,255,255,255,255,255,255,255,255,255},
    {  1,  5, 11,  3,  8, 10,  3,  7,  8,  7,  9,  8,255,255,255},
    {  0,  4,  9,  4, 10,  9, 10,  3,  9,  3,  7,  9,  1,  5, 11},
    {  0,  8,  1,  8, 10,  1, 10,  3,  1,  3,  7,  1,  7, 11,  1},
    {  1, 10, 11,  1,  4, 10, 10,  3, 11,  3,  7, 11,255,255,255},
    {  3,  9, 11,  3,  7,  9,  9,  5, 11,  9,  8,  5,  8,  4,  5},
    {  0,  5,  9,  5, 11,  9, 11,  7,  9, 11,  3,  7,255,255,255},
    {  0,  8,  4,  3,  7, 11,255,255,255,255,255,255,255,255,255},
    {  3,  7, 11,255,255,255,255,255,255,255,255,255,255,255,255},
    {  3, 11,  7,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  3, 11,  7,255,255,255,255,255,255,255,255,255},
    {  0,  9,  5,  3, 11,  7,255,255,255,255,255,255,255,255,255},
    {  3, 11,  7,  4,  8,  5,  8,  9,  5,255,255,255,255,255,255},
    {  1, 10,  4,  3, 11,  7,255,255,255,255,255,255,255,255,255},
    {  0,  1,  8,  1, 10,  8,  3, 11,  7,255,255,255,255,255,255},
    {  0,  9,  5,  1, 10,  4,  3, 11,  7,255,255,255,255,255,255},
    {  1,  8,  5,  1, 10,  8,  8,  9,  5,  3, 11,  7,255,255,255},
    {  1,  5,  3,  5,  7,  3,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5,  3,  5,  7,  3,255,255,255,255,255,255},
    {  0,  9,  1,  9,  7,  1,  7,  3,  1,255,255,255,255,255,255},
    {  1,  4,  3,  4,  8,  3,  8,  7,  3,  8,  9,  7,255,255,255},
    {  3,  5,  7,  3, 10,  5, 10,  4,  5,255,255,255,255,255,255},
    {  0,  7,  8,  0,  5,  7,  7,  3,  8,  3, 10,  8,255,255,255},
    {  0,  9,  4,  9,  7,  4,  7,  3,  4,  3, 10,  4,255,255,255},
    {  3,  8,  7,  3, 10,  8,  8,  9,  7,255,255,255,255,255,255},
    {  2,  8,  6,  3, 11,  7,255,255,255,255,255,255,255,255,255},
    {  0,  4,  2,  4,  6,  2,  3, 11,  7,255,255,255,255,255,255},
    {  0,  9,  5,  2,  8,  6,  3, 11,  7,255,255,255,255,255,255},
    {  2,  4,  6,  2,  9,  4,  9,  5,  4,  3, 11,  7,255,255,255},
    {  1, 10,  4,  2,  8,  6,  3, 11,  7,255,255,255,255,255,255},
    {  0,  6,  2,  0, 10,  6,  0,  1, 10,  3, 11,  7,255,255,255},
    {  0,  9,  5,  1, 10,  4,  2,  8,  6,  3, 11,  7,255,255,255},
    {  1, 10,  5, 10,  6,  5,  6,  2,  5,  2,  9,  5,  3, 11,  7},
    {  1,  5,  3,  5,  7,  3,  2,  8,  6,255,255,255,255,255,255},
    {  0,  4,  2,  4,  6,  2,  1,  5,  3,  5,  7,  3,255,255,255},
    {  0,  9,  1,  9,  7,  1,  7,  3,  1,  2,  8,  6,255,255,255},
    {  1,  4,  3,  4,  6,  3,  6,  2,  3,  2,  9,  3,  9,  7,  3},
    {  2,  8,  6,  3,  5,  7,  3, 10,  5, 10,  4,  5,255,255,255},
    {  0,  5,  2,  5,  7,  2,  7,  3,  2,  3, 10,  2, 10,  6,  2},
    {  0,  9,  4,  9,  7,  4,  7,  3,  4,  3, 10,  4,  2,  8,  6},
    {  2,  7,  6,  2,  9,  7,  7,  3,  6,  3, 10,  6,255,255,255},
    {  2,  3,  9,  3, 11,  9,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  2,  3,  9,  3, 11,  9,255,255,255,255,255,255},
    {  0,  2,  5,  2, 11,  5,  2,  3, 11,255,255,255,255,255,255},
    {  2,  3,  8,  3,  4,  8,  3, 11,  4, 11,  5,  4,255,255,255},
    {  1, 10,  4,  2,  3,  9,  3, 11,  9,255,255,255,255,255,255},
    {  0,  1,  8,  1, 10,  8,  2,  3,  9,  3, 11,  9,255,255,255},
    {  0,  2,  5,  2, 11,  5,  2,  3, 11,  1, 10,  4,255,255,255},
    {  1, 10,  5, 10, 11,  5, 10,  3, 11, 10,  8,  3,  8,  2,  3},
    {  1,  5,  3,  5,  9,  3,  9,  2,  3,255,255,255,255,255,255},
    {  0,  4,  8,  1,  5,  3,  5,  9,  3,  9,  2,  3,255,255,255},
    {  0,  2,  1,  2,  3,  1,255,255,255,255,255,255,255,255,255},
    {  1,  4,  3,  4,  8,  3,  8,  2,  3,255,255,255,255,255,255},
    {  2,  3,  9,  3,  5,  9,  3, 10,  5, 10,  4,  5,255,255,255},
    {  0,  5,  8,  5,  9,  8,  9,  2,  8,  2,  3,  8,  3, 10,  8},
    {  0,  2,  4,  2, 10,  4,  2,  3, 10,255,255,255,255,255,255},
    {  2,  3,  8,  3, 10,  8,255,255,255,255,255,255,255,255,255},
    {  3,  9,  6,  3, 11,  9,  9,  8,  6,255,255,255,255,255,255},
    {  0,  6,  9,  0,  4,  6,  6,  3,  9,  3, 11,  9,255,255,255},
    {  0,  8,  5,  8,  6,  5,  6,  3,  5,  3, 11,  5,255,255,255},
    {  3,  4,  6,  3, 11,  4, 11,  5,  4,255,255,255,255,255,255},
    {  1, 10,  4,  3,  9,  6,  3, 11,  9,  9,  8,  6,255,255,255},
    {  0,  1,  9,  1, 11,  9,  1, 10, 11, 10,  6, 11,  6,  3, 11},
    {  0,  8,  5,  8,  6,  5,  6,  3,  5,  3, 11,  5,  1, 10,  4},
    {  1, 11,  5,  1, 10, 11, 10,  3, 11, 10,  6,  3,255,255,255},
    {  1,  5,  3,  5,  9,  3,  9,  6,  3,  9,  8,  6,255,255,255},
    {  0,  4,  9,  4,  5,  9,  4,  1,  5,  4,  6,  1,  6,  3,  1},
    {  0,  8,  1,  8,  6,  1,  6,  3,  1,255,255,255,255,255,255},
    {  1,  4,  3,  4,  6,  3,255,255,255,255,255,255,255,255,255},
    {  3,  4,  6,  3, 10,  4,  4,  8,  6,  4,  5,  8,  5,  9,  8},
    {  0,  5,  9,  3, 10,  6,255,255,255,255,255,255,255,255,255},
    {  0,  8,  4,  8,  6,  4,  6, 10,  4,  6,  3, 10,255,255,255},
    {  3, 10,  6,255,255,255,255,255,255,255,255,255,255,255,255},
    {  6, 10,  7, 10, 11,  7,255,255,255,255,255,255,255,255,255},
    {  0,  4,  8,  6, 10,  7, 10, 11,  7,255,255,255,255,255,255},
    {  0,  9,  5,  6, 10,  7, 10, 11,  7,255,255,255,255,255,255},
    {  4,  8,  5,  8,  9,  5,  6, 10,  7, 10, 11,  7,255,255,255},
    {  1,  6,  4,  1, 11,  6, 11,  7,  6,255,255,255,255,255,255},
    {  0,  1,  8,  1,  6,  8,  1, 11,  6, 11,  7,  6,255,255,255},
    {  0,  9,  5,  1,  6,  4,  1, 11,  6, 11,  7,  6,255,255,255},
    {  1,  7,  5,  1, 11,  7,  7,  9,  5,  7,  6,  9,  6,  8,  9},
    {  1,  7, 10,  1,  5,  7,  7,  6, 10,255,255,255,255,255,255},
    {  0,  4,  8,  1,  7, 10,  1,  5,  7,  7,  6, 10,255,255,255},
    {  0,  9,  1,  9,  7,  1,  7, 10,  1,  7,  6, 10,255,255,255},
    {  1,  8, 10,  1,  4,  8,  8,  6, 10,  8,  9,  6,  9,  7,  6},
    {  4,  5,  6,  5,  7,  6,255,255,255,255,255,255,255,255,255},
    {  0,  7,  8,  0,  5,  7,  7,  6,  8,255,255,255,255,255,255},
    {  0,  6,  4,  0,  9,  6,  9,  7,  6,255,255,255,255,255,255},
    {  6,  8,  7,  8,  9,  7,255,255,255,255,255,255,255,255,255},
    {  2, 10,  7,  2,  8, 10, 10, 11,  7,255,255,255,255,255,255},
    {  0,  4,  2,  4, 10,  2, 10,  7,  2, 10, 11,  7,255,255,255},
    {  0,  9,  5,  2, 10,  7,  2,  8, 10, 10, 11,  7,255,255,255},
    {  2,  5,  7,  2,  9,  5,  5, 11,  7,  5,  4, 11,  4, 10, 11},
    {  1, 11,  4, 11,  7,  4,  7,  2,  4,  2,  8,  4,255,255,255},
    {  0,  7,  2,  0, 11,  7,  0,  1, 11,255,255,255,255,255,255},
    {  0,  9,  5,  1, 11,  4, 11,  7,  4,  7,  2,  4,  2,  8,  4},
    {  1, 11,  5, 11,  7,  5,  7,  9,  5,  7,  2,  9,255,255,255},
    {  1,  7, 10,  1,  5,  7,  7,  2, 10,  2,  8, 10,255,255,255},
    {  0,  5,  2,  0,  4,  5,  4, 10,  5, 10,  1,  5,  5,  7,  2},
    {  0,  8,  1,  0,  9,  8,  9,  7,  8,  7,  2,  8,  8, 10,  1},
    {  1,  4, 10,  2,  9,  7,255,255,255,255,255,255,255,255,255},
    {  2,  5,  7,  2,  8,  5,  8,  4,  5,255,255,255,255,255,255},
    {  0,  5,  2,  5,  7,  2,255,255,255,255,255,255,255,255,255},
    {  0,  8,  4,  0,  9,  8,  9,  2,  8,  9,  7,  2,255,255,255},
    {  2,  9,  7,255,255,255,255,255,255,255,255,255,255,255,255},
    {  2, 11,  9,  2,  6, 11,  6, 10, 11,255,255,255,255,255,255},
    {  0,  4,  8,  2, 11,  9,  2,  6, 11,  6, 10, 11,255,255,255},
    {  0,  2,  5,  2, 11,  5,  2,  6, 11,  6, 10, 11,255,255,255},
    {  2, 10,  8,  2,  6, 10, 10,  4,  8, 10, 11,  4, 11,  5,  4},
    {  1,  9,  4,  1, 11,  9,  9,  2,  4,  2,  6,  4,255,255,255},
    {  0,  9,  8,  0,  1,  9,  1, 11,  9,  9,  6,  8,  9,  2,  6},
    {  0,  4,  5,  0,  2,  4,  2,  6,  4,  4, 11,  5,  4,  1, 11},
    {  1, 11,  5,  2,  6,  8,255,255,255,255,255,255,255,255,255},
    {  1,  5, 10,  5,  9, 10,  9,  2, 10,  2,  6, 10,255,255,255},
    {  0,  4,  8,  1,  5, 10,  5,  9, 10,  9,  2, 10,  2,  6, 10},
    {  0, 10,  1,  0,  6, 10,  0,  2,  6,255,255,255,255,255,255},
    {  1,  4, 10,  4,  8, 10,  8,  6, 10,  8,  2,  6,255,255,255},
    {  2,  4,  9,  2,  6,  4,  4,  5,  9,255,255,255,255,255,255},
    {  0,  9,  8,  0,  5,  9,  9,  2,  8,  2,  6,  8,255,255,255},
    {  0,  2,  4,  2,  6,  4,255,255,255,255,255,255,255,255,255},
    {  2,  6,  8,255,255,255,255,255,255,255,255,255,255,255,255},
    {  8, 10,  9, 10, 11,  9,255,255,255,255,255,255,255,255,255},
    {  0, 11,  9,  0,  4, 11,  4, 10, 11,255,255,255,255,255,255},
    {  0, 10,  5,  0,  8, 10, 10, 11,  5,255,255,255,255,255,255},
    {  4, 10,  5, 10, 11,  5,255,255,255,255,255,255,255,255,255},
    {  1,  9,  4,  1, 11,  9,  9,  8,  4,255,255,255,255,255,255},
    {  0,  1,  9,  1, 11,  9,255,255,255,255,255,255,255,255,255},
    {  0,  4,  5,  0,  8,  4,  4,  1,  5,  1, 11,  5,255,255,255},
    {  1, 11,  5,255,255,255,255,255,255,255,255,255,255,255,255},
    {  1,  8, 10,  1,  5,  8,  5,  9,  8,255,255,255,255,255,255},
    {  0,  5,  9,  0,  4,  5,  4,  1,  5,  4, 10,  1,255,255,255},
    {  0,  8,  1,  8, 10,  1,255,255,255,255,255,255,255,255,255},
    {  1,  4, 10,255,255,255,255,255,255,255,255,255,255,255,255},
    {  4,  5,  8,  5,  9,  8,255,255,255,255,255,255,255,255,255},
    {  0,  5,  9,255,255,255,255,255,255,255,255,255,255,255,255},
    {  0,  8,  4,255,255,255,255,255,255,255,255,255,255,255,255},
    {255,255,255,255,255,255,255,255,255,255,255,255,255,255,255}
};

HIDDEN const uint8_t *bm_cad_mc_tri_count_table(void) { return k_mc_tri_count; }
HIDDEN const uint8_t *bm_cad_mc_tri_table(void) { return &k_mc_tri_table[0][0]; }

static const double k_cobb_z[25][4] = {
    {-5.77350269189625620e-01, -5.77350269189625620e-01, +5.77350269189625620e-01, 1.00000000000000000e+00},
    {-7.09587307638642306e-01, -3.12876192291592692e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {-7.54020784914540720e-01, +0.00000000000000000e+00, +7.54020784914540720e-01, 8.59116756396540504e-01},
    {-7.09587307638642306e-01, +3.12876192291592692e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {-5.77350269189625620e-01, +5.77350269189625620e-01, +5.77350269189625620e-01, 1.00000000000000000e+00},
    {-3.12876192291592692e-01, -7.09587307638642306e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {-4.05736953829407165e-01, -4.05736953829407165e-01, +1.00000000000548517e+00, 9.08662386158514579e-01},
    {-4.58716852391337471e-01, +0.00000000000000000e+00, +1.09509627803953169e+00, 9.07217577897746263e-01},
    {-4.05736953829407165e-01, +4.05736953829407165e-01, +1.00000000000548517e+00, 9.08662386158514579e-01},
    {-3.12876192291592692e-01, +7.09587307638642306e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {+0.00000000000000000e+00, -7.54020784914540720e-01, +7.54020784914540720e-01, 8.59116756396540504e-01},
    {+0.00000000000000000e+00, -4.58716852391337471e-01, +1.09509627803953169e+00, 9.07217577897746263e-01},
    {+0.00000000000000000e+00, +0.00000000000000000e+00, +1.19170550594396385e+00, 9.79858788518483292e-01},
    {+0.00000000000000000e+00, +4.58716852391337471e-01, +1.09509627803953169e+00, 9.07217577897746263e-01},
    {+0.00000000000000000e+00, +7.54020784914540720e-01, +7.54020784914540720e-01, 8.59116756396540504e-01},
    {+3.12876192291592692e-01, -7.09587307638642306e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {+4.05736953829407165e-01, -4.05736953829407165e-01, +1.00000000000548517e+00, 9.08662386158514579e-01},
    {+4.58716852391337471e-01, +0.00000000000000000e+00, +1.09509627803953169e+00, 9.07217577897746263e-01},
    {+4.05736953829407165e-01, +4.05736953829407165e-01, +1.00000000000548517e+00, 9.08662386158514579e-01},
    {+3.12876192291592692e-01, +7.09587307638642306e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {+5.77350269189625620e-01, -5.77350269189625620e-01, +5.77350269189625620e-01, 1.00000000000000000e+00},
    {+7.09587307638642306e-01, -3.12876192291592692e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {+7.54020784914540720e-01, +0.00000000000000000e+00, +7.54020784914540720e-01, 8.59116756396540504e-01},
    {+7.09587307638642306e-01, +3.12876192291592692e-01, +7.09587307638642306e-01, 8.91211203608397229e-01},
    {+5.77350269189625620e-01, +5.77350269189625620e-01, +5.77350269189625620e-01, 1.00000000000000000e+00}
};

// ---------------------------------------------------------------------------
// Per-thread scratch with pthread_key_t destructor (zero leaks on thread exit)
// ---------------------------------------------------------------------------

typedef struct cad_tls_buf {
    void *ptr;
    size_t cap;
} cad_tls_buf;

static pthread_once_t g_cad_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_cad_tls_key;

static void cad_tls_dtor(void *p)
{
    cad_tls_buf *b = (cad_tls_buf *)p;
    if (b != NULL) {
        free(b->ptr);
        free(b);
    }
}

static void cad_tls_init(void)
{
    (void)pthread_key_create(&g_cad_tls_key, cad_tls_dtor);
}

static void *cad_tls_get(size_t need)
{
    (void)pthread_once(&g_cad_tls_once, cad_tls_init);
    cad_tls_buf *b = (cad_tls_buf *)pthread_getspecific(g_cad_tls_key);
    if (b == NULL) {
        b = (cad_tls_buf *)calloc(1u, sizeof *b);
        if (b == NULL) return NULL;
        (void)pthread_setspecific(g_cad_tls_key, b);
    }
    if (need > b->cap) {
        size_t ncap = need < 4096u ? 4096u : need;
        void *np = realloc(b->ptr, ncap);
        if (np == NULL) return NULL;
        b->ptr = np;
        b->cap = ncap;
    }
    return b->ptr;
}

// ---------------------------------------------------------------------------
// Safe math, status helpers, and overlap checking
// ---------------------------------------------------------------------------

typedef struct cv3 {
    float x, y, z;
} cv3;

static inline cv3 v3_make(float x, float y, float z) { return (cv3){x, y, z}; }
static inline cv3 v3_sub(cv3 a, cv3 b)
{
    return v3_make(a.x - b.x, a.y - b.y, a.z - b.z);
}
static inline cv3 v3_sc(cv3 a, float s)
{
    return v3_make(a.x * s, a.y * s, a.z * s);
}
static inline float v3_dot(cv3 a, cv3 b)
{
    return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x));
}
static inline cv3 v3_cross(cv3 a, cv3 b)
{
    return v3_make(fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)),
                   fmaf(a.x, b.y, -(a.y * b.x)));
}
static inline float v3_maxabs(cv3 a)
{
    return fmaxf(fabsf(a.x), fmaxf(fabsf(a.y), fabsf(a.z)));
}
static inline int v3_isfinite(cv3 a)
{
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z);
}

// Overflow- and FTZ-proof 3D Euclidean norm using direct / m division.
static inline float norm3_safe(cv3 v)
{
    const float m = v3_maxabs(v);
    if (!isfinite(m)) return m;
    if (m == 0.0f) return 0.0f;
    if (m >= 1.0e-15f && m <= 1.0e15f) {
        return sqrtf(fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
    }
    const float sx = v.x / m;
    const float sy = v.y / m;
    const float sz = v.z / m;
    return m * sqrtf(fmaf(sz, sz, fmaf(sy, sy, sx * sx)));
}

static inline float norm2_safe(float x, float y)
{
    const float m = fmaxf(fabsf(x), fabsf(y));
    if (!isfinite(m)) return m;
    if (m == 0.0f) return 0.0f;
    if (m >= 1.0e-15f && m <= 1.0e15f) return sqrtf(fmaf(y, y, x * x));
    const float sx = x / m;
    const float sy = y / m;
    return m * sqrtf(fmaf(sy, sy, sx * sx));
}

static inline cv3 v3_normalize_safe(cv3 v, float *len_out)
{
    const float m = v3_maxabs(v);
    if (!isfinite(m) || m == 0.0f) {
        if (len_out != NULL) *len_out = m;
        return v3_make(0.0f, 0.0f, 0.0f);
    }
    if (m >= 1.0e-15f && m <= 1.0e15f) {
        const float l = sqrtf(fmaf(v.z, v.z, fmaf(v.y, v.y, v.x * v.x)));
        if (len_out != NULL) *len_out = l;
        return l > 0.0f ? v3_make(v.x / l, v.y / l, v.z / l)
                        : v3_make(0.0f, 0.0f, 0.0f);
    }
    const float sx = v.x / m;
    const float sy = v.y / m;
    const float sz = v.z / m;
    const float sl = sqrtf(fmaf(sz, sz, fmaf(sy, sy, sx * sx)));
    if (len_out != NULL) *len_out = m * sl;
    return sl > 0.0f ? v3_make(sx / sl, sy / sl, sz / sl)
                     : v3_make(0.0f, 0.0f, 0.0f);
}

static inline float clampf_cad(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & CAD_ST_MEM) != 0u) return BM_ERR_MEMORY;
    if ((f & CAD_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & CAD_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static uint32_t resolve_threads(const bm_cad_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_CAD_MAX_THREADS) nt = BM_CAD_MAX_THREADS;
    return nt;
}

typedef struct cad_host_range {
    const void *ptr;
    size_t len;
} cad_host_range;

static inline int host_ranges_overlap(cad_host_range a, cad_host_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    const uintptr_t sa = (uintptr_t)a.ptr;
    const uintptr_t sb = (uintptr_t)b.ptr;
    if (sa < sb) return (size_t)(sb - sa) < a.len;
    return (size_t)(sa - sb) < b.len;
}

static int check_host_overlaps(const cad_host_range *outs, size_t n_outs,
                               const cad_host_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (host_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (host_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static void host_vec4_stats(const float *v4, uint32_t count, double *rms_out,
                            double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const float *p = v4 + (size_t)i * 4u;
        for (int c = 0; c < 3; c++) {
            const double a = fabs((double)p[c]);
            if (a > pk) pk = a;
        }
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const float *p = v4 + (size_t)i * 4u;
            for (int c = 0; c < 3; c++) {
                const double r = (double)p[c] / pk;
                ssq += r * r;
            }
        }
        rms = pk * sqrt(ssq / (3.0 * (double)count));
    }
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Descriptor & RPN CSG validation
// ---------------------------------------------------------------------------

bm_status bm_cad_params_check(const bm_cad_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_CAD_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cad_curve_desc_check(const bm_cad_curve_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n_curves == 0u || desc->n_curves > BM_CAD_MAX_CURVES) {
        return BM_ERR_RANGE;
    }
    if (desc->degree == 0u || desc->degree > BM_CAD_MAX_DEGREE) {
        return BM_ERR_RANGE;
    }
    if (desc->n_ctrl <= desc->degree || desc->n_ctrl > BM_CAD_MAX_CURVE_CTRL) {
        return BM_ERR_RANGE;
    }
    if (desc->n_eval == 0u || desc->n_eval > BM_CAD_MAX_EVALS) {
        return BM_ERR_RANGE;
    }
    if ((desc->flags & ~BM_CAD_FLAG_SHARED_KNOTS) != 0u) return BM_ERR_RANGE;
    if ((uint64_t)desc->n_curves * (uint64_t)desc->n_ctrl > (1ull << 26)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status check_patch_dims(uint32_t n_patches, uint32_t nu_ctrl,
                                  uint32_t nv_ctrl, uint32_t deg_u,
                                  uint32_t deg_v, uint32_t flags)
{
    if (n_patches == 0u || n_patches > BM_CAD_MAX_PATCHES) return BM_ERR_RANGE;
    if (deg_u == 0u || deg_u > BM_CAD_MAX_DEGREE || deg_v == 0u ||
        deg_v > BM_CAD_MAX_DEGREE) {
        return BM_ERR_RANGE;
    }
    if (nu_ctrl <= deg_u || nu_ctrl > BM_CAD_MAX_SURF_CTRL ||
        nv_ctrl <= deg_v || nv_ctrl > BM_CAD_MAX_SURF_CTRL) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)nu_ctrl * (uint64_t)nv_ctrl > BM_CAD_MAX_SURF_CTRL_TOTAL) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)n_patches * (uint64_t)nu_ctrl * (uint64_t)nv_ctrl >
        (1ull << 26)) {
        return BM_ERR_RANGE;
    }
    if ((flags & ~BM_CAD_FLAG_SHARED_KNOTS) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cad_surf_desc_check(const bm_cad_surf_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    bm_status st = check_patch_dims(desc->n_patches, desc->nu_ctrl,
                                    desc->nv_ctrl, desc->deg_u, desc->deg_v,
                                    desc->flags);
    if (st != BM_OK) return st;
    if (desc->n_eval == 0u || desc->n_eval > BM_CAD_MAX_EVALS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cad_tess_desc_check(const bm_cad_tess_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->chord_tol)) return BM_ERR_NONFINITE;
    bm_status st = check_patch_dims(desc->n_patches, desc->nu_ctrl,
                                    desc->nv_ctrl, desc->deg_u, desc->deg_v,
                                    desc->flags);
    if (st != BM_OK) return st;
    if (desc->chord_tol <= 0.0f) return BM_ERR_RANGE;
    const uint32_t min_d = desc->min_div == 0u ? 2u : desc->min_div;
    const uint32_t max_d = desc->max_div == 0u ? 256u : desc->max_div;
    if (min_d > BM_CAD_MAX_TESS_DIV || max_d > BM_CAD_MAX_TESS_DIV ||
        min_d > max_d) {
        return BM_ERR_RANGE;
    }
    if (desc->max_verts < 4u || desc->max_tris < 2u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cad_closest_desc_check(const bm_cad_closest_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->tol)) return BM_ERR_NONFINITE;
    bm_status st = check_patch_dims(desc->n_patches, desc->nu_ctrl,
                                    desc->nv_ctrl, desc->deg_u, desc->deg_v,
                                    desc->flags);
    if (st != BM_OK) return st;
    if (desc->n_queries == 0u || desc->n_queries > BM_CAD_MAX_EVALS) {
        return BM_ERR_RANGE;
    }
    if (desc->seed_grid != 0u &&
        (desc->seed_grid < 2u || desc->seed_grid > BM_CAD_MAX_SEED_GRID)) {
        return BM_ERR_RANGE;
    }
    if (desc->max_iters > BM_CAD_MAX_NEWTON_ITERS) return BM_ERR_RANGE;
    if (desc->tol < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cad_ray_desc_check(const bm_cad_ray_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->tol)) return BM_ERR_NONFINITE;
    bm_status st = check_patch_dims(desc->n_patches, desc->nu_ctrl,
                                    desc->nv_ctrl, desc->deg_u, desc->deg_v,
                                    desc->flags);
    if (st != BM_OK) return st;
    if (desc->n_rays == 0u || desc->n_rays > BM_CAD_MAX_EVALS) {
        return BM_ERR_RANGE;
    }
    if (desc->sub_grid > BM_CAD_MAX_RAY_SUBGRID) return BM_ERR_RANGE;
    if (desc->max_iters > BM_CAD_MAX_NEWTON_ITERS) return BM_ERR_RANGE;
    if (desc->tol < 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cad_csg_desc_check(const bm_cad_csg_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!isfinite(desc->origin[0]) || !isfinite(desc->origin[1]) ||
        !isfinite(desc->origin[2]) || !isfinite(desc->spacing[0]) ||
        !isfinite(desc->spacing[1]) || !isfinite(desc->spacing[2]) ||
        !isfinite(desc->iso_level)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->nx < 2u || desc->nx > BM_CAD_MAX_GRID_DIM || desc->ny < 2u ||
        desc->ny > BM_CAD_MAX_GRID_DIM || desc->nz < 2u ||
        desc->nz > BM_CAD_MAX_GRID_DIM) {
        return BM_ERR_RANGE;
    }
    const uint64_t vox = (uint64_t)desc->nx * (uint64_t)desc->ny * (uint64_t)desc->nz;
    if (vox > BM_CAD_MAX_GRID_VOXELS) return BM_ERR_RANGE;
    if (desc->n_ops == 0u || desc->n_ops > BM_CAD_MAX_CSG_OPS) {
        return BM_ERR_RANGE;
    }
    if (desc->spacing[0] <= 0.0f || desc->spacing[1] <= 0.0f ||
        desc->spacing[2] <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (desc->max_verts == 0u || desc->max_tris == 0u) return BM_ERR_RANGE;
    if ((desc->flags & ~BM_CAD_CSG_FLAG_LINEAR_ONLY) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_cad_csg_ops_check(uint32_t n_ops, const bm_cad_csg_op *ops)
{
    if (ops == NULL) return BM_ERR_ARG;
    if (n_ops == 0u || n_ops > BM_CAD_MAX_CSG_OPS) return BM_ERR_RANGE;
    uint32_t flags = 0u;
    int sp = 0;
    int xp = 0;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const bm_cad_csg_op *op = &ops[i];
        const uint32_t code = op->opcode;
        if (code > (uint32_t)BM_CAD_CSG_POP_XFORM) {
            flags |= CAD_ST_RANGE;
            continue;
        }
        // Check all relevant parameters for finiteness first (NONFINITE > RANGE).
        for (int k = 0; k < 16; k++) {
            if (!isfinite(op->params[k])) flags |= CAD_ST_NONFIN;
        }
        switch ((bm_cad_csg_opcode)code) {
        case BM_CAD_CSG_SPHERE:
            if (op->params[0] <= 0.0f) flags |= CAD_ST_RANGE;
            sp++;
            break;
        case BM_CAD_CSG_BOX:
            if (op->params[0] <= 0.0f || op->params[1] <= 0.0f ||
                op->params[2] <= 0.0f) {
                flags |= CAD_ST_RANGE;
            }
            sp++;
            break;
        case BM_CAD_CSG_ROUNDED_BOX:
            if (op->params[0] <= 0.0f || op->params[1] <= 0.0f ||
                op->params[2] <= 0.0f || op->params[3] < 0.0f) {
                flags |= CAD_ST_RANGE;
            }
            sp++;
            break;
        case BM_CAD_CSG_CYLINDER:
        case BM_CAD_CSG_CONE:
        case BM_CAD_CSG_TORUS:
            if (op->params[0] <= 0.0f || op->params[1] <= 0.0f) {
                flags |= CAD_ST_RANGE;
            }
            sp++;
            break;
        case BM_CAD_CSG_CAPSULE:
            if (op->params[0] <= 0.0f || op->params[1] < 0.0f) {
                flags |= CAD_ST_RANGE;
            }
            sp++;
            break;
        case BM_CAD_CSG_PLANE: {
            const float nlen =
                norm3_safe(v3_make(op->params[0], op->params[1], op->params[2]));
            if (!isfinite(nlen)) flags |= CAD_ST_NONFIN;
            else if (nlen <= 0.0f) flags |= CAD_ST_RANGE;
            sp++;
            break;
        }
        case BM_CAD_CSG_UNION:
        case BM_CAD_CSG_INTERSECT:
        case BM_CAD_CSG_DIFF:
            if (sp < 2) flags |= CAD_ST_RANGE;
            else sp--;
            break;
        case BM_CAD_CSG_SMOOTH_UNION:
        case BM_CAD_CSG_SMOOTH_INTER:
        case BM_CAD_CSG_SMOOTH_DIFF:
            if (op->params[0] <= 0.0f) flags |= CAD_ST_RANGE;
            if (sp < 2) flags |= CAD_ST_RANGE;
            else sp--;
            break;
        case BM_CAD_CSG_PUSH_XFORM:
            if (op->params[12] < 0.0f) flags |= CAD_ST_RANGE;
            xp++;
            if (xp > (int)BM_CAD_MAX_CSG_XFORM) flags |= CAD_ST_RANGE;
            break;
        case BM_CAD_CSG_POP_XFORM:
            if (xp <= 0 || sp < 1) flags |= CAD_ST_RANGE;
            else xp--;
            break;
        }
        if (sp > (int)BM_CAD_MAX_CSG_STACK) flags |= CAD_ST_RANGE;
    }
    if (sp != 1 || xp != 0) flags |= CAD_ST_RANGE;
    return flags_to_status(flags);
}

// ---------------------------------------------------------------------------
// Core Cox-de Boor span finder and Algorithm A2.3 basis + derivatives
// ---------------------------------------------------------------------------

static uint32_t validate_knots(uint32_t n_ctrl, uint32_t degree,
                               const float *knots)
{
    uint32_t flags = 0u;
    const uint32_t nk = n_ctrl + degree + 1u;
    for (uint32_t i = 0u; i < nk; i++) {
        if (!isfinite(knots[i])) flags |= CAD_ST_NONFIN;
        if (i > 0u && isfinite(knots[i]) && isfinite(knots[i - 1u]) &&
            knots[i] < knots[i - 1u]) {
            flags |= CAD_ST_RANGE;
        }
    }
    if ((flags & CAD_ST_NONFIN) == 0u) {
        if (!(knots[degree] < knots[n_ctrl])) flags |= CAD_ST_RANGE;
    }
    return flags;
}

static uint32_t validate_ctrl(uint32_t count, const float *ctrl)
{
    uint32_t flags = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        const float *p = ctrl + (size_t)i * 4u;
        if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
            !isfinite(p[3])) {
            flags |= CAD_ST_NONFIN;
        } else if (p[3] <= 0.0f) {
            flags |= CAD_ST_RANGE;
        }
    }
    return flags;
}

static inline uint32_t find_knot_span(uint32_t n_ctrl, uint32_t p, float u,
                                      const float *U)
{
    if (u >= U[n_ctrl]) {
        uint32_t s = n_ctrl - 1u;
        while (s > p && U[s] >= U[n_ctrl]) s--;
        return s;
    }
    if (u <= U[p]) {
        uint32_t s = p;
        while (s + 1u < n_ctrl && U[s + 1u] <= U[p]) s++;
        return s;
    }
    uint32_t lo = p;
    uint32_t hi = n_ctrl;
    uint32_t mid = (lo + hi) >> 1;
    while (u < U[mid] || u >= U[mid + 1u]) {
        if (u < U[mid]) hi = mid;
        else lo = mid;
        mid = (lo + hi) >> 1;
    }
    return mid;
}

// Cox-de Boor Algorithm A2.3: computes ders[k][j] for k = 0..n_der, j = 0..p.
// Uses direct division (never reciprocal multiplication) for extreme-knot safety.
static inline void basis_funs_ders(uint32_t span, float u, uint32_t p,
                                   uint32_t max_der, const float *U,
                                   float ders[4][8])
{
    if (p == 3u) {
        const float k0 = U[span - 2u], k1 = U[span - 1u], k2 = U[span];
        const float k3 = U[span + 1u], k4 = U[span + 2u], k5 = U[span + 3u];
        const float d10 = k3 - k2;
        const float b10 = (k3 - u) / d10, b11 = (u - k2) / d10;
        const float d20 = k3 - k1, d21 = k4 - k2;
        const float q0 = b10 / d20, q1 = b11 / d21;
        const float b20 = (k3 - u) * q0;
        const float b21 = fmaf(u - k1, q0, (k4 - u) * q1);
        const float b22 = (u - k2) * q1;
        const float d30 = k3 - k0, d31 = k4 - k1, d32 = k5 - k2;
        const float t0 = b20 / d30, t1 = b21 / d31, t2 = b22 / d32;
        ders[0][0] = (k3 - u) * t0;
        ders[0][1] = fmaf(u - k0, t0, (k4 - u) * t1);
        ders[0][2] = fmaf(u - k1, t1, (k5 - u) * t2);
        ders[0][3] = (u - k2) * t2;
        if (max_der >= 1u) {
            ders[1][0] = -3.0f * t0;
            ders[1][1] = 3.0f * (t0 - t1);
            ders[1][2] = 3.0f * (t1 - t2);
            ders[1][3] = 3.0f * t2;
        }
        if (max_der >= 2u) {
            const float u0 = q0 / d30, u1 = (q0 - q1) / d31, u2 = q1 / d32;
            ders[2][0] = 6.0f * u0;
            ders[2][1] = -6.0f * (u0 + u1);
            ders[2][2] = 6.0f * (u1 - u2);
            ders[2][3] = 6.0f * u2;
        }
        if (max_der >= 3u) {
            const float i20 = (1.0f / d10) / d20, i21 = (1.0f / d10) / d21;
            const float c0 = i20 / d30, c1 = (i20 + i21) / d31, c2 = i21 / d32;
            ders[3][0] = -6.0f * c0;
            ders[3][1] = 6.0f * (c0 + c1);
            ders[3][2] = -6.0f * (c1 + c2);
            ders[3][3] = 6.0f * c2;
        }
        return;
    }
    if (p == 2u) {
        const float k0 = U[span - 1u], k1 = U[span], k2 = U[span + 1u], k3 = U[span + 2u];
        const float d10 = k2 - k1;
        const float b10 = (k2 - u) / d10, b11 = (u - k1) / d10;
        const float d20 = k2 - k0, d21 = k3 - k1;
        const float t0 = b10 / d20, t1 = b11 / d21;
        ders[0][0] = (k2 - u) * t0;
        ders[0][1] = fmaf(u - k0, t0, (k3 - u) * t1);
        ders[0][2] = (u - k1) * t1;
        if (max_der >= 1u) {
            ders[1][0] = -2.0f * t0;
            ders[1][1] = 2.0f * (t0 - t1);
            ders[1][2] = 2.0f * t1;
        }
        if (max_der >= 2u) {
            const float c0 = (2.0f / d10) / d20, c1 = (2.0f / d10) / d21;
            ders[2][0] = c0;
            ders[2][1] = -(c0 + c1);
            ders[2][2] = c1;
        }
        if (max_der >= 3u) {
            ders[3][0] = 0.0f; ders[3][1] = 0.0f; ders[3][2] = 0.0f;
        }
        return;
    }
    if (p == 1u) {
        const float k0 = U[span], k1 = U[span + 1u], d10 = k1 - k0;
        ders[0][0] = (k1 - u) / d10;
        ders[0][1] = (u - k0) / d10;
        if (max_der >= 1u) { ders[1][0] = -1.0f / d10; ders[1][1] = 1.0f / d10; }
        for (uint32_t k = 2u; k <= max_der; k++) { ders[k][0] = 0.0f; ders[k][1] = 0.0f; }
        return;
    }
    float ndu[8][8];
    float left[8];
    float right[8];
    ndu[0][0] = 1.0f;
    for (uint32_t j = 1u; j <= p; j++) {
        left[j] = u - U[span + 1u - j];
        right[j] = U[span + j] - u;
        float saved = 0.0f;
        for (uint32_t r = 0u; r < j; r++) {
            const float denom = right[r + 1u] + left[j - r];
            ndu[j][r] = denom;
            const float temp = ndu[r][j - 1u] / denom;
            ndu[r][j] = fmaf(right[r + 1u], temp, saved);
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    for (uint32_t j = 0u; j <= p; j++) ders[0][j] = ndu[j][p];
    const uint32_t n_der = max_der < p ? max_der : p;
    for (uint32_t k = 1u; k <= max_der; k++) {
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] = 0.0f;
    }
    if (n_der == 0u) return;

    float a[2][4];
    for (uint32_t r = 0u; r <= p; r++) {
        uint32_t s1 = 0u;
        uint32_t s2 = 1u;
        a[0][0] = 1.0f;
        for (uint32_t k = 1u; k <= n_der; k++) {
            float d = 0.0f;
            const int rk = (int)r - (int)k;
            const int pk = (int)p - (int)k;
            if ((int)r >= (int)k) {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            const int j1 = (rk >= -1) ? 1 : -rk;
            const int j2 = ((int)r - 1 <= pk) ? (int)k - 1 : (int)p - (int)r;
            for (int j = j1; j <= j2; j++) {
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
                d = fmaf(a[s2][j], ndu[rk + j][pk], d);
            }
            if ((int)r <= pk) {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                d = fmaf(a[s2][k], ndu[r][pk], d);
            }
            ders[k][r] = d;
            const uint32_t tmp = s1;
            s1 = s2;
            s2 = tmp;
        }
    }
    float fac = (float)p;
    for (uint32_t k = 1u; k <= n_der; k++) {
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] *= fac;
        fac *= (float)(p - k);
    }
}

// ---------------------------------------------------------------------------
// Public pure CAD geometry helpers
// ---------------------------------------------------------------------------

bm_status bm_cad_bspline_basis_f32(uint32_t degree, uint32_t n_ctrl,
                                   const float *knots, float u,
                                   uint32_t max_deriv, uint32_t *span_out,
                                   float *ders_out)
{
    if (knots == NULL || span_out == NULL || ders_out == NULL) {
        return BM_ERR_ARG;
    }
    if (degree == 0u || degree > BM_CAD_MAX_DEGREE || n_ctrl <= degree ||
        n_ctrl > BM_CAD_MAX_CURVE_CTRL || max_deriv > 3u) {
        return BM_ERR_RANGE;
    }
    uint32_t fl = validate_knots(n_ctrl, degree, knots);
    if (!isfinite(u)) fl |= CAD_ST_NONFIN;
    else if ((fl & CAD_ST_NONFIN) == 0u && (u < knots[degree] || u > knots[n_ctrl])) {
        fl |= CAD_ST_RANGE;
    }
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t span = find_knot_span(n_ctrl, degree, u, knots);
    float ders[4][8];
    basis_funs_ders(span, u, degree, max_deriv, knots, ders);
    *span_out = span;
    for (uint32_t k = 0u; k <= max_deriv; k++) {
        for (uint32_t j = 0u; j <= degree; j++) {
            ders_out[k * (degree + 1u) + j] = ders[k][j];
        }
    }
    return BM_OK;
}

bm_status bm_cad_curve_insert_knot_f32(uint32_t degree, uint32_t n_ctrl,
                                       const float *ctrl_in,
                                       const float *knots_in, float u_bar,
                                       float *ctrl_out, float *knots_out)
{
    if (ctrl_in == NULL || knots_in == NULL || ctrl_out == NULL ||
        knots_out == NULL) {
        return BM_ERR_ARG;
    }
    if (degree == 0u || degree > BM_CAD_MAX_DEGREE || n_ctrl <= degree ||
        n_ctrl >= BM_CAD_MAX_CURVE_CTRL) {
        return BM_ERR_RANGE;
    }
    const cad_host_range outs[2] = {
        {ctrl_out, (size_t)(n_ctrl + 1u) * 16u},
        {knots_out, (size_t)(n_ctrl + degree + 2u) * 4u}};
    const cad_host_range ins[2] = {
        {ctrl_in, (size_t)n_ctrl * 16u},
        {knots_in, (size_t)(n_ctrl + degree + 1u) * 4u}};
    if (check_host_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    uint32_t fl = validate_knots(n_ctrl, degree, knots_in) |
                  validate_ctrl(n_ctrl, ctrl_in);
    if (!isfinite(u_bar)) fl |= CAD_ST_NONFIN;
    else if ((fl & CAD_ST_NONFIN) == 0u &&
             (u_bar < knots_in[degree] || u_bar > knots_in[n_ctrl])) {
        fl |= CAD_ST_RANGE;
    }
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t k = find_knot_span(n_ctrl, degree, u_bar, knots_in);
    const uint32_t nk = n_ctrl + degree + 1u;
    for (uint32_t i = 0u; i <= k; i++) knots_out[i] = knots_in[i];
    knots_out[k + 1u] = u_bar;
    for (uint32_t i = k + 1u; i < nk; i++) knots_out[i + 1u] = knots_in[i];

    // Boehm's rule in double precision homogeneous space for exact invariance.
    for (uint32_t i = 0u; i <= k - degree; i++) {
        memcpy(ctrl_out + (size_t)i * 4u, ctrl_in + (size_t)i * 4u, 16u);
    }
    for (uint32_t i = k + 1u; i <= n_ctrl; i++) {
        memcpy(ctrl_out + (size_t)i * 4u, ctrl_in + (size_t)(i - 1u) * 4u, 16u);
    }
    for (uint32_t i = k - degree + 1u; i <= k; i++) {
        const double denom = (double)knots_in[i + degree] - (double)knots_in[i];
        const double alpha =
            denom > 0.0 ? ((double)u_bar - (double)knots_in[i]) / denom : 0.0;
        const double oma = 1.0 - alpha;
        const float *pa = ctrl_in + (size_t)(i - 1u) * 4u;
        const float *pb = ctrl_in + (size_t)i * 4u;
        const double wa = (double)pa[3];
        const double wb = (double)pb[3];
        const double wn = oma * wa + alpha * wb;
        float *po = ctrl_out + (size_t)i * 4u;
        po[0] = (float)((oma * wa * (double)pa[0] + alpha * wb * (double)pb[0]) / wn);
        po[1] = (float)((oma * wa * (double)pa[1] + alpha * wb * (double)pb[1]) / wn);
        po[2] = (float)((oma * wa * (double)pa[2] + alpha * wb * (double)pb[2]) / wn);
        po[3] = (float)wn;
    }
    return BM_OK;
}

bm_status bm_cad_make_circle_f32(const float center[3], float radius,
                                 float *ctrl_out, float *knots_out)
{
    if (center == NULL || ctrl_out == NULL || knots_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(center[0]) || !isfinite(center[1]) || !isfinite(center[2]) ||
        !isfinite(radius)) {
        return BM_ERR_NONFINITE;
    }
    if (radius <= 0.0f) return BM_ERR_RANGE;
    const float h = 0.70710678118654752440f;
    static const float xy[9][2] = {
        { 1.0f,  0.0f}, { 1.0f,  1.0f}, { 0.0f,  1.0f},
        {-1.0f,  1.0f}, {-1.0f,  0.0f}, {-1.0f, -1.0f},
        { 0.0f, -1.0f}, { 1.0f, -1.0f}, { 1.0f,  0.0f}};
    const float w[9] = {1.0f, h, 1.0f, h, 1.0f, h, 1.0f, h, 1.0f};
    for (int i = 0; i < 9; i++) {
        ctrl_out[i * 4 + 0] = center[0] + radius * xy[i][0];
        ctrl_out[i * 4 + 1] = center[1] + radius * xy[i][1];
        ctrl_out[i * 4 + 2] = center[2];
        ctrl_out[i * 4 + 3] = w[i];
    }
    static const float kv[12] = {0.0f, 0.0f, 0.0f, 0.25f, 0.25f, 0.5f,
                                 0.5f, 0.75f, 0.75f, 1.0f, 1.0f, 1.0f};
    memcpy(knots_out, kv, sizeof kv);
    return BM_OK;
}

bm_status bm_cad_make_sphere_cube6_f32(const float center[3], float radius,
                                       float *ctrl_out, float *knots_out)
{
    if (center == NULL || ctrl_out == NULL || knots_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(center[0]) || !isfinite(center[1]) || !isfinite(center[2]) ||
        !isfinite(radius)) {
        return BM_ERR_NONFINITE;
    }
    if (radius <= 0.0f) return BM_ERR_RANGE;
    // 6 proper (+1 determinant) cube-face rotations of the +Z Cobb face.
    static const float R[6][3][3] = {
        {{ 1.0f,  0.0f,  0.0f}, { 0.0f,  1.0f,  0.0f}, { 0.0f,  0.0f,  1.0f}},
        {{ 1.0f,  0.0f,  0.0f}, { 0.0f, -1.0f,  0.0f}, { 0.0f,  0.0f, -1.0f}},
        {{ 0.0f,  0.0f,  1.0f}, { 0.0f,  1.0f,  0.0f}, {-1.0f,  0.0f,  0.0f}},
        {{ 0.0f,  0.0f, -1.0f}, { 0.0f,  1.0f,  0.0f}, { 1.0f,  0.0f,  0.0f}},
        {{ 1.0f,  0.0f,  0.0f}, { 0.0f,  0.0f,  1.0f}, { 0.0f, -1.0f,  0.0f}},
        {{ 1.0f,  0.0f,  0.0f}, { 0.0f,  0.0f, -1.0f}, { 0.0f,  1.0f,  0.0f}}};
    for (int f = 0; f < 6; f++) {
        float *dst = ctrl_out + (size_t)f * 25u * 4u;
        for (int idx = 0; idx < 25; idx++) {
            const double x = k_cobb_z[idx][0];
            const double y = k_cobb_z[idx][1];
            const double z = k_cobb_z[idx][2];
            const double rx = (double)R[f][0][0] * x + (double)R[f][0][1] * y +
                              (double)R[f][0][2] * z;
            const double ry = (double)R[f][1][0] * x + (double)R[f][1][1] * y +
                              (double)R[f][1][2] * z;
            const double rz = (double)R[f][2][0] * x + (double)R[f][2][1] * y +
                              (double)R[f][2][2] * z;
            dst[idx * 4 + 0] = (float)((double)center[0] + (double)radius * rx);
            dst[idx * 4 + 1] = (float)((double)center[1] + (double)radius * ry);
            dst[idx * 4 + 2] = (float)((double)center[2] + (double)radius * rz);
            dst[idx * 4 + 3] = (float)k_cobb_z[idx][3];
        }
    }
    static const float kv[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    memcpy(knots_out, kv, sizeof kv);
    return BM_OK;
}

bm_status bm_cad_make_torus_f32(const float center[3], float major_r,
                                float minor_r, float *ctrl_out,
                                float *knots_u_out, float *knots_v_out)
{
    if (center == NULL || ctrl_out == NULL || knots_u_out == NULL ||
        knots_v_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(center[0]) || !isfinite(center[1]) || !isfinite(center[2]) ||
        !isfinite(major_r) || !isfinite(minor_r)) {
        return BM_ERR_NONFINITE;
    }
    if (major_r <= 0.0f || minor_r <= 0.0f || minor_r >= major_r) {
        return BM_ERR_RANGE;
    }
    const double h = 0.70710678118654752440;
    static const double cs[9][2] = {
        { 1.0,  0.0}, { 1.0,  1.0}, { 0.0,  1.0},
        {-1.0,  1.0}, {-1.0,  0.0}, {-1.0, -1.0},
        { 0.0, -1.0}, { 1.0, -1.0}, { 1.0,  0.0}};
    const double wt[9] = {1.0, h, 1.0, h, 1.0, h, 1.0, h, 1.0};
    for (int i = 0; i < 9; i++) {
        for (int j = 0; j < 9; j++) {
            const double rho = (double)major_r + (double)minor_r * cs[j][0];
            const double z = (double)minor_r * cs[j][1];
            float *dst = ctrl_out + (size_t)(i * 9 + j) * 4u;
            dst[0] = (float)((double)center[0] + rho * cs[i][0]);
            dst[1] = (float)((double)center[1] + rho * cs[i][1]);
            dst[2] = (float)((double)center[2] + z);
            dst[3] = (float)(wt[i] * wt[j]);
        }
    }
    static const float kv[12] = {0.0f, 0.0f, 0.0f, 0.25f, 0.25f, 0.5f,
                                 0.5f, 0.75f, 0.75f, 1.0f, 1.0f, 1.0f};
    memcpy(knots_u_out, kv, sizeof kv);
    memcpy(knots_v_out, kv, sizeof kv);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Rational NURBS Curve Evaluation (10-core ARM64 NEON)
// ---------------------------------------------------------------------------

static inline void eval_curve_one(uint32_t n_ctrl, uint32_t p,
                                  const float *ctrl_c, const float *knots_c,
                                  float u, uint32_t k_max, cv3 *pos, cv3 *d1,
                                  cv3 *d2, cv3 *tan_out, float *kap_out,
                                  float *tau_out, uint32_t *st_flags)
{
    const uint32_t span = find_knot_span(n_ctrl, p, u, knots_c);
    float ders[4][8];
    basis_funs_ders(span, u, p, k_max, knots_c, ders);

    // Inspect local span scale for exact power-of-two ldexp normalization when
    // coordinates or weights leave [1e-8, 1e8] (zero cost on normal CAD scales).
    float p_max = 0.0f;
    float w_max = 0.0f;
    for (uint32_t j = 0u; j <= p; j++) {
        const float *cp = ctrl_c + (size_t)(span - p + j) * 4u;
        const float pm = fmaxf(fabsf(cp[0]), fmaxf(fabsf(cp[1]), fabsf(cp[2])));
        if (pm > p_max) p_max = pm;
        if (cp[3] > w_max) w_max = cp[3];
    }
    int pe = 0;
    int we = 0;
    int do_scale = 0;
    if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||
        (w_max < 1.0e-8f || w_max > 1.0e8f)) {
        if (p_max > 0.0f) (void)frexpf(p_max, &pe);
        (void)frexpf(w_max, &we);
        do_scale = 1;
    }

    float32x4_t H0 = vdupq_n_f32(0.0f);
    float32x4_t H1 = vdupq_n_f32(0.0f);
    float32x4_t H2 = vdupq_n_f32(0.0f);
    float32x4_t H3 = vdupq_n_f32(0.0f);
    const float ps = do_scale ? ldexpf(1.0f, -pe) : 1.0f;
    const float ws = do_scale ? ldexpf(1.0f, -we) : 1.0f;
    const float32x4_t psv = {ps, ps, ps, 1.0f};

    for (uint32_t j = 0u; j <= p; j++) {
        float32x4_t cp = vld1q_f32(ctrl_c + (size_t)(span - p + j) * 4u);
        if (do_scale) cp = vmulq_f32(cp, psv);
        const float wj = do_scale ? (vgetq_lane_f32(cp, 3) * ws)
                                  : vgetq_lane_f32(cp, 3);
        float32x4_t hw = vmulq_n_f32(cp, wj);
        hw = vsetq_lane_f32(wj, hw, 3);
        H0 = vfmaq_n_f32(H0, hw, ders[0][j]);
        if (k_max >= 1u) H1 = vfmaq_n_f32(H1, hw, ders[1][j]);
        if (k_max >= 2u) H2 = vfmaq_n_f32(H2, hw, ders[2][j]);
        if (k_max >= 3u) H3 = vfmaq_n_f32(H3, hw, ders[3][j]);
    }

    float h0[4], h1[4], h2[4], h3[4];
    vst1q_f32(h0, H0);
    if (h0[3] < 1.0e-30f) {
        // Wide weight ratio across span (e.g. w_0=1e-20, w_1=1e20 at u=0):
        // rescale weights by the maximum basis-active weight so H0.w is O(1)
        // with full 24-bit mantissa (avoiding CPU subnormals and GPU FTZ 0).
        float w_act = 0.0f;
        for (uint32_t j = 0u; j <= p; j++) {
            if (ders[0][j] > 0.0f) {
                const float wj = ctrl_c[(size_t)(span - p + j) * 4u + 3u];
                if (wj > w_act) w_act = wj;
            }
        }
        if (w_act > 0.0f) {
            int wae = 0;
            (void)frexpf(w_act, &wae);
            const float wsa = ldexpf(1.0f, -wae);
            H0 = vdupq_n_f32(0.0f);
            H1 = vdupq_n_f32(0.0f);
            H2 = vdupq_n_f32(0.0f);
            H3 = vdupq_n_f32(0.0f);
            for (uint32_t j = 0u; j <= p; j++) {
                float32x4_t cp = vld1q_f32(ctrl_c + (size_t)(span - p + j) * 4u);
                if (do_scale) cp = vmulq_f32(cp, psv);
                const float wj = vgetq_lane_f32(cp, 3) * wsa;
                float32x4_t hw = vmulq_n_f32(cp, wj);
                hw = vsetq_lane_f32(wj, hw, 3);
                if (ders[0][j] != 0.0f) H0 = vfmaq_n_f32(H0, hw, ders[0][j]);
                if (k_max >= 1u && ders[1][j] != 0.0f) H1 = vfmaq_n_f32(H1, hw, ders[1][j]);
                if (k_max >= 2u && ders[2][j] != 0.0f) H2 = vfmaq_n_f32(H2, hw, ders[2][j]);
                if (k_max >= 3u && ders[3][j] != 0.0f) H3 = vfmaq_n_f32(H3, hw, ders[3][j]);
            }
            vst1q_f32(h0, H0);
        }
    }
    const float w0 = h0[3];
    const cv3 cn = v3_make(h0[0] / w0, h0[1] / w0, h0[2] / w0);
    const float pu = do_scale ? ldexpf(1.0f, pe) : 1.0f;
    *pos = do_scale ? v3_sc(cn, pu) : cn;
    if (!v3_isfinite(*pos)) *st_flags |= CAD_ST_NONFIN;

    if (k_max == 0u) return;
    vst1q_f32(h1, H1);
    const float w1 = h1[3];
    const cv3 c1n = v3_make(fmaf(-w1, cn.x, h1[0]) / w0,
                            fmaf(-w1, cn.y, h1[1]) / w0,
                            fmaf(-w1, cn.z, h1[2]) / w0);
    if (d1 != NULL) {
        *d1 = do_scale ? v3_sc(c1n, pu) : c1n;
        if (!v3_isfinite(*d1)) *st_flags |= CAD_ST_NONFIN;
    }

    float l1 = 0.0f;
    const cv3 tn = v3_normalize_safe(c1n, &l1);
    if (tan_out != NULL) {
        *tan_out = tn;
        if (!v3_isfinite(tn)) *st_flags |= CAD_ST_NONFIN;
    }
    if (k_max == 1u) return;

    vst1q_f32(h2, H2);
    const float w2 = h2[3];
    const cv3 c2n =
        v3_make(fmaf(-w2, cn.x, fmaf(-2.0f * w1, c1n.x, h2[0])) / w0,
                fmaf(-w2, cn.y, fmaf(-2.0f * w1, c1n.y, h2[1])) / w0,
                fmaf(-w2, cn.z, fmaf(-2.0f * w1, c1n.z, h2[2])) / w0);
    if (d2 != NULL) {
        *d2 = do_scale ? v3_sc(c2n, pu) : c2n;
        if (!v3_isfinite(*d2)) *st_flags |= CAD_ST_NONFIN;
    }

    // Reparameterization-invariant scaling for kappa and tau when knot domain
    // leaves normal range (keeps ||c1_s|| in [0.5, 1) so c1 x c2 and l1^3 never
    // overflow or flush to zero under FTZ).
    int de = 0;
    int do_dscale = (l1 > 0.0f && (l1 < 1.0e-6f || l1 > 1.0e6f));
    if (do_dscale) (void)frexpf(l1, &de);
    const cv3 c1s = do_dscale
                        ? v3_make(ldexpf(c1n.x, -de), ldexpf(c1n.y, -de),
                                  ldexpf(c1n.z, -de))
                        : c1n;
    const cv3 c2s = do_dscale
                        ? v3_make(ldexpf(c2n.x, -2 * de), ldexpf(c2n.y, -2 * de),
                                  ldexpf(c2n.z, -2 * de))
                        : c2n;
    const float l1s = do_dscale ? ldexpf(l1, -de) : l1;
    const cv3 bn = v3_cross(c1s, c2s);
    const float lb = norm3_safe(bn);
    if (kap_out != NULL) {
        float kn = 0.0f;
        if (l1s > 0.0f && lb > 0.0f) {
            kn = ((lb / l1s) / l1s) / l1s;
        }
        const float kap = do_scale ? ldexpf(kn, -pe) : kn;
        *kap_out = kap;
        if (!isfinite(kap)) *st_flags |= CAD_ST_NONFIN;
    }
    if (k_max < 3u || tau_out == NULL) return;

    vst1q_f32(h3, H3);
    const float w3 = h3[3];
    const cv3 c3n =
        v3_make(fmaf(-w3, cn.x,
                     fmaf(-3.0f * w2, c1n.x, fmaf(-3.0f * w1, c2n.x, h3[0]))) /
                    w0,
                fmaf(-w3, cn.y,
                     fmaf(-3.0f * w2, c1n.y, fmaf(-3.0f * w1, c2n.y, h3[1]))) /
                    w0,
                fmaf(-w3, cn.z,
                     fmaf(-3.0f * w2, c1n.z, fmaf(-3.0f * w1, c2n.z, h3[2]))) /
                    w0);
    const cv3 c3s = do_dscale
                        ? v3_make(ldexpf(c3n.x, -3 * de), ldexpf(c3n.y, -3 * de),
                                  ldexpf(c3n.z, -3 * de))
                        : c3n;
    float taun = 0.0f;
    const float l2s = norm3_safe(c2s);
    if (lb > 1.0e-12f * l1s * (l2s + 1.0e-30f)) {
        const float num = v3_dot(bn, c3s);
        taun = (num / lb) / lb;
    }
    const float tau = do_scale ? ldexpf(taun, -pe) : taun;
    *tau_out = tau;
    if (!isfinite(tau)) *st_flags |= CAD_ST_NONFIN;
}

typedef struct curve_job_s {
    const bm_cad_curve_desc *desc;
    const float *ctrl;
    const float *knots;
    const float *u;
    const uint32_t *curve_ids;
    float *pos_out;
    float *d1_out;
    float *d2_out;
    float *tan_out;
    float *kap_out;
    float *tau_out;
    uint32_t lo;
    uint32_t hi;
    uint32_t k_max;
    uint32_t per_curve;
    _Atomic uint32_t flags;
} curve_job_s;

static void curve_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    curve_job_s *j = (curve_job_s *)vctx;
    const uint32_t total = j->hi - j->lo;
    const uint32_t a = j->lo + (uint32_t)((uint64_t)total * idx / chunks);
    const uint32_t b = j->lo + (uint32_t)((uint64_t)total * (idx + 1u) / chunks);
    const uint32_t nc = j->desc->n_curves;
    const uint32_t nctrl = j->desc->n_ctrl;
    const uint32_t p = j->desc->degree;
    const uint32_t nk = nctrl + p + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    uint32_t fl = 0u;

    for (uint32_t k = a; k < b; k++) {
        uint32_t cid = 0u;
        if (j->curve_ids != NULL) {
            cid = j->curve_ids[k];
            if (cid >= nc) {
                fl |= CAD_ST_RANGE;
                continue;
            }
        } else if (nc > 1u) {
            cid = k / j->per_curve;
        }
        const float uk = j->u[k];
        if (!isfinite(uk)) {
            fl |= CAD_ST_NONFIN;
            continue;
        }
        const float *kc = shared_k ? j->knots : (j->knots + (size_t)cid * nk);
        if (uk < kc[p] || uk > kc[nctrl]) {
            fl |= CAD_ST_RANGE;
            continue;
        }
        const float *cc = j->ctrl + (size_t)cid * nctrl * 4u;
        cv3 pos, d1, d2, tn;
        float kap = 0.0f, tau = 0.0f;
        eval_curve_one(nctrl, p, cc, kc, uk, j->k_max, &pos,
                       j->d1_out != NULL ? &d1 : NULL,
                       j->d2_out != NULL ? &d2 : NULL,
                       j->tan_out != NULL ? &tn : NULL,
                       j->kap_out != NULL ? &kap : NULL,
                       j->tau_out != NULL ? &tau : NULL, &fl);
        float *po = j->pos_out + (size_t)k * 4u;
        po[0] = pos.x; po[1] = pos.y; po[2] = pos.z; po[3] = 0.0f;
        if (j->d1_out != NULL) {
            float *o = j->d1_out + (size_t)k * 4u;
            o[0] = d1.x; o[1] = d1.y; o[2] = d1.z; o[3] = 0.0f;
        }
        if (j->d2_out != NULL) {
            float *o = j->d2_out + (size_t)k * 4u;
            o[0] = d2.x; o[1] = d2.y; o[2] = d2.z; o[3] = 0.0f;
        }
        if (j->tan_out != NULL) {
            float *o = j->tan_out + (size_t)k * 4u;
            o[0] = tn.x; o[1] = tn.y; o[2] = tn.z; o[3] = 0.0f;
        }
        if (j->kap_out != NULL) j->kap_out[k] = kap;
        if (j->tau_out != NULL) j->tau_out[k] = tau;
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

HIDDEN bm_status bm_cad_validate_curves(const bm_cad_curve_desc *desc,
                                        const float *ctrl, const float *knots)
{
    uint32_t fl = validate_ctrl(desc->n_curves * desc->n_ctrl, ctrl);
    const uint32_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_curves;
    const uint32_t nk = desc->n_ctrl + desc->degree + 1u;
    for (uint32_t c = 0u; c < nk_sets; c++) {
        fl |= validate_knots(desc->n_ctrl, desc->degree, knots + (size_t)c * nk);
    }
    return flags_to_status(fl);
}

HIDDEN bm_status bm_cad_cpu_curve_eval_range(
    const bm_cad_curve_desc *desc, const float *ctrl, const float *knots,
    const float *u, const uint32_t *curve_ids, uint32_t lo, uint32_t hi,
    float *pos_out, float *d1_out, float *d2_out, float *tangent_out,
    float *kappa_out, float *tau_out, uint32_t threads)
{
    if (hi <= lo) return BM_OK;
    const uint32_t k_max =
        tau_out != NULL ? 3u
        : (d2_out != NULL || kappa_out != NULL) ? 2u
        : (d1_out != NULL || tangent_out != NULL) ? 1u
                                                  : 0u;
    curve_job_s job = {
        desc, ctrl, knots, u, curve_ids, pos_out, d1_out, d2_out, tangent_out,
        kappa_out, tau_out, lo, hi, k_max,
        desc->n_curves > 1u ? (desc->n_eval / desc->n_curves) : desc->n_eval, 0u};
    const uint32_t cnt = hi - lo;
    uint32_t chunks = bm_linalg_chunks_for((size_t)cnt * 128u, threads);
    if (chunks > cnt) chunks = cnt;
    if (chunks == 0u) chunks = 1u;
    if (threads <= 1u || chunks <= 1u) {
        curve_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(curve_worker, &job, threads, chunks);
    }
    return flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
}

bm_status bm_cpu_cad_curve_eval_f32(const bm_cad_curve_desc *desc,
                                    const float *ctrl, const float *knots,
                                    const float *u, const uint32_t *curve_ids,
                                    float *pos_out, float *d1_out,
                                    float *d2_out, float *tangent_out,
                                    float *kappa_out, float *tau_out,
                                    const bm_cad_params *params,
                                    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ctrl == NULL || knots == NULL || u == NULL ||
        pos_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_curve_desc_check(desc);
    if (st != BM_OK) return st;
    if (curve_ids == NULL && desc->n_curves > 1u &&
        (desc->n_eval % desc->n_curves) != 0u) {
        return BM_ERR_RANGE;
    }

    const size_t ne = desc->n_eval;
    const size_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_curves;
    const cad_host_range outs[6] = {
        {pos_out, ne * 16u},
        {d1_out, d1_out ? ne * 16u : 0u},
        {d2_out, d2_out ? ne * 16u : 0u},
        {tangent_out, tangent_out ? ne * 16u : 0u},
        {kappa_out, kappa_out ? ne * 4u : 0u},
        {tau_out, tau_out ? ne * 4u : 0u}};
    const cad_host_range ins[4] = {
        {ctrl, (size_t)desc->n_curves * desc->n_ctrl * 16u},
        {knots, nk_sets * (desc->n_ctrl + desc->degree + 1u) * 4u},
        {u, ne * 4u},
        {curve_ids, curve_ids ? ne * 4u : 0u}};
    if (check_host_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

    uint32_t fl = validate_ctrl(desc->n_curves * desc->n_ctrl, ctrl);
    const uint32_t nk = desc->n_ctrl + desc->degree + 1u;
    for (uint32_t c = 0u; c < (uint32_t)nk_sets; c++) {
        fl |= validate_knots(desc->n_ctrl, desc->degree, knots + (size_t)c * nk);
    }
    // Check u finiteness across all queries so NONFINITE always outranks RANGE.
    for (uint32_t k = 0u; k < desc->n_eval; k++) {
        if (!isfinite(u[k])) fl |= CAD_ST_NONFIN;
    }
    st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t nt =
        resolve_threads(params, (uint64_t)desc->n_eval * (desc->degree + 1u) * 16u);
    st = bm_cad_cpu_curve_eval_range(desc, ctrl, knots, u, curve_ids, 0u,
                                     desc->n_eval, pos_out, d1_out, d2_out,
                                     tangent_out, kappa_out, tau_out, nt);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = desc->n_eval;
        host_vec4_stats(pos_out, desc->n_eval, &info->output_rms,
                        &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Tensor-Product Rational NURBS Surface Evaluation (10-core NEON)
// ---------------------------------------------------------------------------

typedef struct surf_eval_res {
    cv3 pos;
    cv3 du, dv;
    cv3 duu, duv, dvv;
    cv3 normal;
    bm_cad_surf_ff ff;
    float curv[4]; // K, H, kappa1, kappa2
} surf_eval_res;

static inline void eval_surf_one(uint32_t nu_ctrl, uint32_t nv_ctrl,
                                 uint32_t pu, uint32_t pv,
                                 const float *ctrl_p, const float *ku,
                                 const float *kv, float u, float v,
                                 uint32_t max_der, int want_normal,
                                 int want_ff, int want_curv,
                                 surf_eval_res *out, uint32_t *st_flags)
{
    const uint32_t su = find_knot_span(nu_ctrl, pu, u, ku);
    const uint32_t sv = find_knot_span(nv_ctrl, pv, v, kv);
    float du_b[4][8];
    float dv_b[4][8];
    basis_funs_ders(su, u, pu, max_der, ku, du_b);
    basis_funs_ders(sv, v, pv, max_der, kv, dv_b);

    float p_max = 0.0f;
    float w_max = 0.0f;
    for (uint32_t i = 0u; i <= pu; i++) {
        const float *row =
            ctrl_p + ((size_t)(su - pu + i) * nv_ctrl + (sv - pv)) * 4u;
        for (uint32_t j = 0u; j <= pv; j++) {
            const float *cp = row + (size_t)j * 4u;
            const float pm =
                fmaxf(fabsf(cp[0]), fmaxf(fabsf(cp[1]), fabsf(cp[2])));
            if (pm > p_max) p_max = pm;
            if (cp[3] > w_max) w_max = cp[3];
        }
    }
    int pe = 0;
    int we = 0;
    int do_scale = 0;
    if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||
        (w_max < 1.0e-8f || w_max > 1.0e8f)) {
        if (p_max > 0.0f) (void)frexpf(p_max, &pe);
        (void)frexpf(w_max, &we);
        do_scale = 1;
    }
    const float ps = do_scale ? ldexpf(1.0f, -pe) : 1.0f;
    const float ws = do_scale ? ldexpf(1.0f, -we) : 1.0f;
    const float32x4_t psv = {ps, ps, ps, 1.0f};

    // Factored contraction: contract in v first, then contract in u.
    float32x4_t H00 = vdupq_n_f32(0.0f);
    float32x4_t H10 = vdupq_n_f32(0.0f);
    float32x4_t H01 = vdupq_n_f32(0.0f);
    float32x4_t H20 = vdupq_n_f32(0.0f);
    float32x4_t H11 = vdupq_n_f32(0.0f);
    float32x4_t H02 = vdupq_n_f32(0.0f);

    for (uint32_t i = 0u; i <= pu; i++) {
        const float *row =
            ctrl_p + ((size_t)(su - pu + i) * nv_ctrl + (sv - pv)) * 4u;
        float32x4_t t0 = vdupq_n_f32(0.0f);
        float32x4_t t1 = vdupq_n_f32(0.0f);
        float32x4_t t2 = vdupq_n_f32(0.0f);
        for (uint32_t j = 0u; j <= pv; j++) {
            float32x4_t cp = vld1q_f32(row + (size_t)j * 4u);
            if (do_scale) cp = vmulq_f32(cp, psv);
            const float wj = do_scale ? (vgetq_lane_f32(cp, 3) * ws)
                                      : vgetq_lane_f32(cp, 3);
            float32x4_t hw = vmulq_n_f32(cp, wj);
            hw = vsetq_lane_f32(wj, hw, 3);
            t0 = vfmaq_n_f32(t0, hw, dv_b[0][j]);
            if (max_der >= 1u) t1 = vfmaq_n_f32(t1, hw, dv_b[1][j]);
            if (max_der >= 2u) t2 = vfmaq_n_f32(t2, hw, dv_b[2][j]);
        }
        H00 = vfmaq_n_f32(H00, t0, du_b[0][i]);
        if (max_der >= 1u) {
            H10 = vfmaq_n_f32(H10, t0, du_b[1][i]);
            H01 = vfmaq_n_f32(H01, t1, du_b[0][i]);
        }
        if (max_der >= 2u) {
            H20 = vfmaq_n_f32(H20, t0, du_b[2][i]);
            H11 = vfmaq_n_f32(H11, t1, du_b[1][i]);
            H02 = vfmaq_n_f32(H02, t2, du_b[0][i]);
        }
    }

    float a00[4], a10[4], a01[4], a20[4], a11[4], a02[4];
    vst1q_f32(a00, H00);
    if (a00[3] < 1.0e-30f) {
        float w_act = 0.0f;
        for (uint32_t i = 0u; i <= pu; i++) {
            if (!(du_b[0][i] > 0.0f)) continue;
            const float *row =
                ctrl_p + ((size_t)(su - pu + i) * nv_ctrl + (sv - pv)) * 4u;
            for (uint32_t j = 0u; j <= pv; j++) {
                if (dv_b[0][j] > 0.0f) {
                    const float wj = row[(size_t)j * 4u + 3u];
                    if (wj > w_act) w_act = wj;
                }
            }
        }
        if (w_act > 0.0f) {
            int wae = 0;
            (void)frexpf(w_act, &wae);
            const float wsa = ldexpf(1.0f, -wae);
            H00 = vdupq_n_f32(0.0f); H10 = vdupq_n_f32(0.0f); H01 = vdupq_n_f32(0.0f);
            H20 = vdupq_n_f32(0.0f); H11 = vdupq_n_f32(0.0f); H02 = vdupq_n_f32(0.0f);
            for (uint32_t i = 0u; i <= pu; i++) {
                const float *row =
                    ctrl_p + ((size_t)(su - pu + i) * nv_ctrl + (sv - pv)) * 4u;
                float32x4_t t0 = vdupq_n_f32(0.0f);
                float32x4_t t1 = vdupq_n_f32(0.0f);
                float32x4_t t2 = vdupq_n_f32(0.0f);
                for (uint32_t j = 0u; j <= pv; j++) {
                    float32x4_t cp = vld1q_f32(row + (size_t)j * 4u);
                    if (do_scale) cp = vmulq_f32(cp, psv);
                    const float wj = vgetq_lane_f32(cp, 3) * wsa;
                    float32x4_t hw = vmulq_n_f32(cp, wj);
                    hw = vsetq_lane_f32(wj, hw, 3);
                    if (dv_b[0][j] != 0.0f) t0 = vfmaq_n_f32(t0, hw, dv_b[0][j]);
                    if (max_der >= 1u && dv_b[1][j] != 0.0f) t1 = vfmaq_n_f32(t1, hw, dv_b[1][j]);
                    if (max_der >= 2u && dv_b[2][j] != 0.0f) t2 = vfmaq_n_f32(t2, hw, dv_b[2][j]);
                }
                if (du_b[0][i] != 0.0f) H00 = vfmaq_n_f32(H00, t0, du_b[0][i]);
                if (max_der >= 1u) {
                    if (du_b[1][i] != 0.0f) H10 = vfmaq_n_f32(H10, t0, du_b[1][i]);
                    if (du_b[0][i] != 0.0f) H01 = vfmaq_n_f32(H01, t1, du_b[0][i]);
                }
                if (max_der >= 2u) {
                    if (du_b[2][i] != 0.0f) H20 = vfmaq_n_f32(H20, t0, du_b[2][i]);
                    if (du_b[1][i] != 0.0f) H11 = vfmaq_n_f32(H11, t1, du_b[1][i]);
                    if (du_b[0][i] != 0.0f) H02 = vfmaq_n_f32(H02, t2, du_b[0][i]);
                }
            }
            vst1q_f32(a00, H00);
        }
    }
    const float w00 = a00[3];
    const cv3 sn = v3_make(a00[0] / w00, a00[1] / w00, a00[2] / w00);
    const float pu_sc = do_scale ? ldexpf(1.0f, pe) : 1.0f;
    out->pos = do_scale ? v3_sc(sn, pu_sc) : sn;
    if (!v3_isfinite(out->pos)) *st_flags |= CAD_ST_NONFIN;
    if (max_der == 0u) return;

    vst1q_f32(a10, H10);
    vst1q_f32(a01, H01);
    const float w10 = a10[3];
    const float w01 = a01[3];
    const cv3 sun = v3_make(fmaf(-w10, sn.x, a10[0]) / w00,
                            fmaf(-w10, sn.y, a10[1]) / w00,
                            fmaf(-w10, sn.z, a10[2]) / w00);
    const cv3 svn = v3_make(fmaf(-w01, sn.x, a01[0]) / w00,
                            fmaf(-w01, sn.y, a01[1]) / w00,
                            fmaf(-w01, sn.z, a01[2]) / w00);
    out->du = do_scale ? v3_sc(sun, pu_sc) : sun;
    out->dv = do_scale ? v3_sc(svn, pu_sc) : svn;
    if (!v3_isfinite(out->du) || !v3_isfinite(out->dv)) {
        *st_flags |= CAD_ST_NONFIN;
    }

    float nlen = 0.0f;
    cv3 nhat = v3_make(0.0f, 0.0f, 0.0f);
    int de = 0;
    int do_dscale = 0;
    cv3 sus = sun, svs = svn;
    if (want_normal || want_ff || want_curv) {
        const float d1m = fmaxf(v3_maxabs(sun), v3_maxabs(svn));
        if (d1m > 0.0f && (d1m < 1.0e-6f || d1m > 1.0e6f)) {
            (void)frexpf(d1m, &de);
            do_dscale = 1;
            sus = v3_make(ldexpf(sun.x, -de), ldexpf(sun.y, -de),
                          ldexpf(sun.z, -de));
            svs = v3_make(ldexpf(svn.x, -de), ldexpf(svn.y, -de),
                          ldexpf(svn.z, -de));
        }
        nhat = v3_normalize_safe(v3_cross(sus, svs), &nlen);
        out->normal = nhat;
        if (!v3_isfinite(nhat)) *st_flags |= CAD_ST_NONFIN;
    }
    if (max_der < 2u) return;

    vst1q_f32(a20, H20);
    vst1q_f32(a11, H11);
    vst1q_f32(a02, H02);
    const float w20 = a20[3];
    const float w11 = a11[3];
    const float w02 = a02[3];
    const cv3 suun =
        v3_make(fmaf(-w20, sn.x, fmaf(-2.0f * w10, sun.x, a20[0])) / w00,
                fmaf(-w20, sn.y, fmaf(-2.0f * w10, sun.y, a20[1])) / w00,
                fmaf(-w20, sn.z, fmaf(-2.0f * w10, sun.z, a20[2])) / w00);
    const cv3 suvn = v3_make(
        fmaf(-w11, sn.x, fmaf(-w01, sun.x, fmaf(-w10, svn.x, a11[0]))) / w00,
        fmaf(-w11, sn.y, fmaf(-w01, sun.y, fmaf(-w10, svn.y, a11[1]))) / w00,
        fmaf(-w11, sn.z, fmaf(-w01, sun.z, fmaf(-w10, svn.z, a11[2]))) / w00);
    const cv3 svvn =
        v3_make(fmaf(-w02, sn.x, fmaf(-2.0f * w01, svn.x, a02[0])) / w00,
                fmaf(-w02, sn.y, fmaf(-2.0f * w01, svn.y, a02[1])) / w00,
                fmaf(-w02, sn.z, fmaf(-2.0f * w01, svn.z, a02[2])) / w00);
    out->duu = do_scale ? v3_sc(suun, pu_sc) : suun;
    out->duv = do_scale ? v3_sc(suvn, pu_sc) : suvn;
    out->dvv = do_scale ? v3_sc(svvn, pu_sc) : svvn;
    if (!v3_isfinite(out->duu) || !v3_isfinite(out->duv) ||
        !v3_isfinite(out->dvv)) {
        *st_flags |= CAD_ST_NONFIN;
    }

    if (!want_ff && !want_curv) return;
    const cv3 suus = do_dscale
                         ? v3_make(ldexpf(suun.x, -2 * de),
                                   ldexpf(suun.y, -2 * de),
                                   ldexpf(suun.z, -2 * de))
                         : suun;
    const cv3 suvs = do_dscale
                         ? v3_make(ldexpf(suvn.x, -2 * de),
                                   ldexpf(suvn.y, -2 * de),
                                   ldexpf(suvn.z, -2 * de))
                         : suvn;
    const cv3 svvs = do_dscale
                         ? v3_make(ldexpf(svvn.x, -2 * de),
                                   ldexpf(svvn.y, -2 * de),
                                   ldexpf(svvn.z, -2 * de))
                         : svvn;
    const float En = v3_dot(sus, sus);
    const float Fn = v3_dot(sus, svs);
    const float Gn = v3_dot(svs, svs);
    const float Ln = v3_dot(suus, nhat);
    const float Mn = v3_dot(suvs, nhat);
    const float Nn = v3_dot(svvs, nhat);
    if (want_ff) {
        const int eff_e1 = 2 * (pe + de);
        const int eff_e2 = pe + 2 * de;
        out->ff.E = (do_scale || do_dscale) ? ldexpf(En, eff_e1) : En;
        out->ff.F = (do_scale || do_dscale) ? ldexpf(Fn, eff_e1) : Fn;
        out->ff.G = (do_scale || do_dscale) ? ldexpf(Gn, eff_e1) : Gn;
        out->ff.L = (do_scale || do_dscale) ? ldexpf(Ln, eff_e2) : Ln;
        out->ff.M = (do_scale || do_dscale) ? ldexpf(Mn, eff_e2) : Mn;
        out->ff.N = (do_scale || do_dscale) ? ldexpf(Nn, eff_e2) : Nn;
        out->ff.pad0 = 0.0f;
        out->ff.pad1 = 0.0f;
        if (!isfinite(out->ff.E) || !isfinite(out->ff.F) ||
            !isfinite(out->ff.G) || !isfinite(out->ff.L) ||
            !isfinite(out->ff.M) || !isfinite(out->ff.N)) {
            *st_flags |= CAD_ST_NONFIN;
        }
    }
    if (want_curv) {
        float Kn = 0.0f, Hn = 0.0f, k1n = 0.0f, k2n = 0.0f;
        if (nlen > 0.0f) {
            // det1 = ||Su x Sv||^2 = EG - F^2 without catastrophic cancellation.
            // Shape operator I^-1 II = (1/det1)*[[GL-FM, GM-FN], [EM-FL, EN-FM]].
            // Kahan exact 2-product differences keep (k1 - k2) = O(eps) even at
            // umbilic points (e.g. spheres where H^2 == K).
            const float det1 = nlen * nlen;
            if (det1 > 0.0f) {
                const float mn2 = Mn * Mn;
                const float ln_m2 =
                    fmaf(Ln, Nn, -mn2) + fmaf(-Mn, Mn, mn2);
                const float fm = Fn * Mn;
                const float fm_e = fmaf(-Fn, Mn, fm);
                const float gl_fm = fmaf(Gn, Ln, -fm) + fm_e;
                const float en_fm = fmaf(En, Nn, -fm) + fm_e;
                const float fn_p = Fn * Nn;
                const float gm_fn = fmaf(Gn, Mn, -fn_p) + fmaf(-Fn, Nn, fn_p);
                const float fl_p = Fn * Ln;
                const float em_fl = fmaf(En, Mn, -fl_p) + fmaf(-Fn, Ln, fl_p);
                Kn = ln_m2 / det1;
                Hn = (gl_fm + en_fm) / (2.0f * det1);
                const float hdiff = (gl_fm - en_fm) / (2.0f * det1);
                const float b0 = gm_fn / det1;
                const float c0 = em_fl / det1;
                const float rdisc =
                    sqrtf(fmaxf(0.0f, fmaf(hdiff, hdiff, b0 * c0)));
                k1n = Hn + rdisc;
                k2n = Hn - rdisc;
            }
        }
        out->curv[0] = do_scale ? ldexpf(Kn, -2 * pe) : Kn;
        out->curv[1] = do_scale ? ldexpf(Hn, -pe) : Hn;
        out->curv[2] = do_scale ? ldexpf(k1n, -pe) : k1n;
        out->curv[3] = do_scale ? ldexpf(k2n, -pe) : k2n;
        if (!isfinite(out->curv[0]) || !isfinite(out->curv[1]) ||
            !isfinite(out->curv[2]) || !isfinite(out->curv[3])) {
            *st_flags |= CAD_ST_NONFIN;
        }
    }
}

HIDDEN bm_status bm_cad_validate_patches(uint32_t n_patches, uint32_t nu_ctrl,
                                         uint32_t nv_ctrl, uint32_t deg_u,
                                         uint32_t deg_v, uint32_t flags,
                                         const float *ctrl,
                                         const float *knots_u,
                                         const float *knots_v)
{
    uint32_t fl = validate_ctrl(n_patches * nu_ctrl * nv_ctrl, ctrl);
    const uint32_t nk_sets =
        (flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : n_patches;
    const uint32_t nku = nu_ctrl + deg_u + 1u;
    const uint32_t nkv = nv_ctrl + deg_v + 1u;
    for (uint32_t p = 0u; p < nk_sets; p++) {
        fl |= validate_knots(nu_ctrl, deg_u, knots_u + (size_t)p * nku);
        fl |= validate_knots(nv_ctrl, deg_v, knots_v + (size_t)p * nkv);
    }
    return flags_to_status(fl);
}

typedef struct surf_job_s {
    const bm_cad_surf_desc *desc;
    const float *ctrl;
    const float *ku;
    const float *kv;
    const float *uv;
    const uint32_t *patch_ids;
    float *pos_out;
    float *normal_out;
    float *du_out;
    float *dv_out;
    float *duu_out;
    float *duv_out;
    float *dvv_out;
    bm_cad_surf_ff *ff_out;
    float *curv_out;
    uint32_t lo;
    uint32_t hi;
    uint32_t max_der;
    uint32_t per_patch;
    _Atomic uint32_t flags;
} surf_job_s;

static void surf_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    surf_job_s *j = (surf_job_s *)vctx;
    const uint32_t total = j->hi - j->lo;
    const uint32_t a = j->lo + (uint32_t)((uint64_t)total * idx / chunks);
    const uint32_t b = j->lo + (uint32_t)((uint64_t)total * (idx + 1u) / chunks);
    const uint32_t np = j->desc->n_patches;
    const uint32_t nuc = j->desc->nu_ctrl;
    const uint32_t nvc = j->desc->nv_ctrl;
    const uint32_t pu = j->desc->deg_u;
    const uint32_t pv = j->desc->deg_v;
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    const int want_n = j->normal_out != NULL;
    const int want_ff = j->ff_out != NULL;
    const int want_c = j->curv_out != NULL;
    uint32_t fl = 0u;

    for (uint32_t k = a; k < b; k++) {
        uint32_t pid = 0u;
        if (j->patch_ids != NULL) {
            pid = j->patch_ids[k];
            if (pid >= np) {
                fl |= CAD_ST_RANGE;
                continue;
            }
        } else if (np > 1u) {
            pid = k / j->per_patch;
        }
        const float uk = j->uv[(size_t)k * 2u + 0u];
        const float vk = j->uv[(size_t)k * 2u + 1u];
        if (!isfinite(uk) || !isfinite(vk)) {
            fl |= CAD_ST_NONFIN;
            continue;
        }
        const float *kup = shared_k ? j->ku : (j->ku + (size_t)pid * nku);
        const float *kvp = shared_k ? j->kv : (j->kv + (size_t)pid * nkv);
        if (uk < kup[pu] || uk > kup[nuc] || vk < kvp[pv] || vk > kvp[nvc]) {
            fl |= CAD_ST_RANGE;
            continue;
        }
        const float *cp = j->ctrl + (size_t)pid * nuc * nvc * 4u;
        surf_eval_res r;
        eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, uk, vk, j->max_der,
                      want_n, want_ff, want_c, &r, &fl);
        float *po = j->pos_out + (size_t)k * 4u;
        po[0] = r.pos.x; po[1] = r.pos.y; po[2] = r.pos.z; po[3] = 0.0f;
        if (j->normal_out != NULL) {
            float *o = j->normal_out + (size_t)k * 4u;
            o[0] = r.normal.x; o[1] = r.normal.y; o[2] = r.normal.z; o[3] = 0.0f;
        }
        if (j->du_out != NULL) {
            float *o = j->du_out + (size_t)k * 4u;
            o[0] = r.du.x; o[1] = r.du.y; o[2] = r.du.z; o[3] = 0.0f;
        }
        if (j->dv_out != NULL) {
            float *o = j->dv_out + (size_t)k * 4u;
            o[0] = r.dv.x; o[1] = r.dv.y; o[2] = r.dv.z; o[3] = 0.0f;
        }
        if (j->duu_out != NULL) {
            float *o = j->duu_out + (size_t)k * 4u;
            o[0] = r.duu.x; o[1] = r.duu.y; o[2] = r.duu.z; o[3] = 0.0f;
        }
        if (j->duv_out != NULL) {
            float *o = j->duv_out + (size_t)k * 4u;
            o[0] = r.duv.x; o[1] = r.duv.y; o[2] = r.duv.z; o[3] = 0.0f;
        }
        if (j->dvv_out != NULL) {
            float *o = j->dvv_out + (size_t)k * 4u;
            o[0] = r.dvv.x; o[1] = r.dvv.y; o[2] = r.dvv.z; o[3] = 0.0f;
        }
        if (j->ff_out != NULL) j->ff_out[k] = r.ff;
        if (j->curv_out != NULL) {
            memcpy(j->curv_out + (size_t)k * 4u, r.curv, 16u);
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

HIDDEN bm_status bm_cad_cpu_surf_eval_range(
    const bm_cad_surf_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *uv, const uint32_t *patch_ids,
    uint32_t lo, uint32_t hi, float *pos_out, float *normal_out, float *du_out,
    float *dv_out, float *duu_out, float *duv_out, float *dvv_out,
    bm_cad_surf_ff *ff_out, float *curv_out, uint32_t threads)
{
    if (hi <= lo) return BM_OK;
    const uint32_t max_der =
        (duu_out != NULL || duv_out != NULL || dvv_out != NULL ||
         ff_out != NULL || curv_out != NULL)
            ? 2u
        : (normal_out != NULL || du_out != NULL || dv_out != NULL) ? 1u
                                                                   : 0u;
    surf_job_s job = {
        desc, ctrl, knots_u, knots_v, uv, patch_ids, pos_out, normal_out,
        du_out, dv_out, duu_out, duv_out, dvv_out, ff_out, curv_out, lo, hi,
        max_der,
        desc->n_patches > 1u ? (desc->n_eval / desc->n_patches) : desc->n_eval,
        0u};
    const uint32_t cnt = hi - lo;
    uint32_t chunks = bm_linalg_chunks_for((size_t)cnt * 256u, threads);
    if (chunks > cnt) chunks = cnt;
    if (chunks == 0u) chunks = 1u;
    if (threads <= 1u || chunks <= 1u) {
        surf_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(surf_worker, &job, threads, chunks);
    }
    return flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
}

bm_status bm_cpu_cad_surf_eval_f32(
    const bm_cad_surf_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *uv, const uint32_t *patch_ids,
    float *pos_out, float *normal_out, float *du_out, float *dv_out,
    float *duu_out, float *duv_out, float *dvv_out, bm_cad_surf_ff *ff_out,
    float *curv_out, const bm_cad_params *params, bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ctrl == NULL || knots_u == NULL || knots_v == NULL ||
        uv == NULL || pos_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_surf_desc_check(desc);
    if (st != BM_OK) return st;
    if (patch_ids == NULL && desc->n_patches > 1u &&
        (desc->n_eval % desc->n_patches) != 0u) {
        return BM_ERR_RANGE;
    }

    const size_t ne = desc->n_eval;
    const size_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_patches;
    const cad_host_range outs[9] = {
        {pos_out, ne * 16u},
        {normal_out, normal_out ? ne * 16u : 0u},
        {du_out, du_out ? ne * 16u : 0u},
        {dv_out, dv_out ? ne * 16u : 0u},
        {duu_out, duu_out ? ne * 16u : 0u},
        {duv_out, duv_out ? ne * 16u : 0u},
        {dvv_out, dvv_out ? ne * 16u : 0u},
        {ff_out, ff_out ? ne * sizeof(bm_cad_surf_ff) : 0u},
        {curv_out, curv_out ? ne * 16u : 0u}};
    const cad_host_range ins[5] = {
        {ctrl, (size_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16u},
        {knots_u, nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4u},
        {knots_v, nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4u},
        {uv, ne * 8u},
        {patch_ids, patch_ids ? ne * 4u : 0u}};
    if (check_host_overlaps(outs, 9u, ins, 5u)) return BM_ERR_ARG;

    uint32_t fl = validate_ctrl(desc->n_patches * desc->nu_ctrl * desc->nv_ctrl, ctrl);
    const uint32_t nku = desc->nu_ctrl + desc->deg_u + 1u;
    const uint32_t nkv = desc->nv_ctrl + desc->deg_v + 1u;
    for (uint32_t p = 0u; p < (uint32_t)nk_sets; p++) {
        fl |= validate_knots(desc->nu_ctrl, desc->deg_u, knots_u + (size_t)p * nku);
        fl |= validate_knots(desc->nv_ctrl, desc->deg_v, knots_v + (size_t)p * nkv);
    }
    for (uint32_t k = 0u; k < desc->n_eval; k++) {
        if (!isfinite(uv[(size_t)k * 2u]) || !isfinite(uv[(size_t)k * 2u + 1u])) {
            fl |= CAD_ST_NONFIN;
        }
    }
    st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_eval * (desc->deg_u + 1u) * (desc->deg_v + 1u) * 8u);
    st = bm_cad_cpu_surf_eval_range(desc, ctrl, knots_u, knots_v, uv, patch_ids,
                                    0u, desc->n_eval, pos_out, normal_out,
                                    du_out, dv_out, duu_out, duv_out, dvv_out,
                                    ff_out, curv_out, nt);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = desc->n_eval;
        host_vec4_stats(pos_out, desc->n_eval, &info->output_rms,
                        &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Adaptive Chordal-Error NURBS Surface Tessellation
// ---------------------------------------------------------------------------

static inline uint32_t tess_div_from_bound(float span_len, float m_diag,
                                           float chord_tol, uint32_t min_d,
                                           uint32_t max_d)
{
    if (!(m_diag > 0.0f) || !(span_len > 0.0f)) return min_d;
    // Budget 0.40 * chord_tol per axis => 0.125 * h^2 * (M_uu + M_uv) <= 0.40 * tol
    // => h <= sqrt(3.2 * tol / (M_uu + M_uv)) => n >= span_len * sqrt((M_uu + M_uv) / (3.2 * tol))
    const float ratio = m_diag / (3.2f * chord_tol);
    if (!isfinite(ratio)) return max_d;
    const float nf = ceilf(span_len * sqrtf(ratio));
    if (!isfinite(nf) || nf >= (float)max_d) return max_d;
    const uint32_t n = (uint32_t)nf;
    return n < min_d ? min_d : n;
}

typedef struct tess_job_s {
    const bm_cad_tess_desc *desc;
    const float *ctrl;
    const float *ku;
    const float *kv;
    uint32_t *nu_arr;
    uint32_t *nv_arr;
    const uint32_t *v_off;
    const uint32_t *t_off;
    float *verts_out;
    float *normals_out;
    float *uvs_out;
    uint32_t *indices_out;
    uint32_t min_d;
    uint32_t max_d;
    _Atomic uint32_t flags;
} tess_job_s;

static void tess_measure_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    tess_job_s *j = (tess_job_s *)vctx;
    const uint32_t np = j->desc->n_patches;
    const uint32_t p0 = (uint32_t)((uint64_t)np * idx / chunks);
    const uint32_t p1 = (uint32_t)((uint64_t)np * (idx + 1u) / chunks);
    const uint32_t nuc = j->desc->nu_ctrl;
    const uint32_t nvc = j->desc->nv_ctrl;
    const uint32_t pu = j->desc->deg_u;
    const uint32_t pv = j->desc->deg_v;
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    uint32_t fl = 0u;

    for (uint32_t p = p0; p < p1; p++) {
        const float *cp = j->ctrl + (size_t)p * nuc * nvc * 4u;
        const float *kup = shared_k ? j->ku : (j->ku + (size_t)p * nku);
        const float *kvp = shared_k ? j->kv : (j->kv + (size_t)p * nkv);
        const float u0 = kup[pu], u1 = kup[nuc];
        const float v0 = kvp[pv], v1 = kvp[nvc];
        const float du = u1 - u0;
        const float dv = v1 - v0;
        float m_uu = 0.0f, m_uv = 0.0f, m_vv = 0.0f;
        for (uint32_t iu = 0u; iu < CAD_TESS_PROBE; iu++) {
            const float tu = (float)iu / (float)(CAD_TESS_PROBE - 1u);
            const float u = fmaf(tu, du, u0);
            for (uint32_t iv = 0u; iv < CAD_TESS_PROBE; iv++) {
                const float tv = (float)iv / (float)(CAD_TESS_PROBE - 1u);
                const float v = fmaf(tv, dv, v0);
                surf_eval_res r;
                eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 2u, 0, 0, 0,
                              &r, &fl);
                const float luu = norm3_safe(r.duu);
                const float luv = norm3_safe(r.duv);
                const float lvv = norm3_safe(r.dvv);
                if (luu > m_uu) m_uu = luu;
                if (luv > m_uv) m_uv = luv;
                if (lvv > m_vv) m_vv = lvv;
            }
        }
        j->nu_arr[p] = tess_div_from_bound(du, m_uu + m_uv, j->desc->chord_tol,
                                           j->min_d, j->max_d);
        j->nv_arr[p] = tess_div_from_bound(dv, m_vv + m_uv, j->desc->chord_tol,
                                           j->min_d, j->max_d);
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

static void tess_emit_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    tess_job_s *j = (tess_job_s *)vctx;
    const uint32_t np = j->desc->n_patches;
    const uint32_t p0 = (uint32_t)((uint64_t)np * idx / chunks);
    const uint32_t p1 = (uint32_t)((uint64_t)np * (idx + 1u) / chunks);
    const uint32_t nuc = j->desc->nu_ctrl;
    const uint32_t nvc = j->desc->nv_ctrl;
    const uint32_t pu = j->desc->deg_u;
    const uint32_t pv = j->desc->deg_v;
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    uint32_t fl = 0u;

    for (uint32_t p = p0; p < p1; p++) {
        const float *cp = j->ctrl + (size_t)p * nuc * nvc * 4u;
        const float *kup = shared_k ? j->ku : (j->ku + (size_t)p * nku);
        const float *kvp = shared_k ? j->kv : (j->kv + (size_t)p * nkv);
        const float u0 = kup[pu], u1 = kup[nuc];
        const float v0 = kvp[pv], v1 = kvp[nvc];
        const float du = u1 - u0;
        const float dv = v1 - v0;
        const uint32_t nu = j->nu_arr[p];
        const uint32_t nv = j->nv_arr[p];
        const uint32_t vb = j->v_off[p];
        const uint32_t tb = j->t_off[p];
        const uint32_t nv1 = nv + 1u;

        // Precompute v basis functions and derivatives across iv = 0..nv.
        const size_t v_need =
            (size_t)nv1 * (sizeof(uint32_t) + 16u * sizeof(float)) +
            (size_t)nvc * 2u * 4u * sizeof(float);
        uint8_t *tls = (uint8_t *)cad_tls_get(v_need);
        if (tls == NULL) {
            fl |= CAD_ST_MEM;
            continue;
        }
        uint32_t *sv_arr = (uint32_t *)tls;
        float *bv0_arr = (float *)(sv_arr + nv1);
        float *bv1_arr = bv0_arr + (size_t)nv1 * 8u;
        float *row_h0 = bv1_arr + (size_t)nv1 * 8u;
        float *row_hu = row_h0 + (size_t)nvc * 4u;

        // Patch-level scale for exact power-of-two ldexp normalization.
        float p_max = 0.0f, w_max = 0.0f;
        for (uint32_t k = 0u; k < nuc * nvc; k++) {
            const float *q = cp + (size_t)k * 4u;
            const float pm = fmaxf(fabsf(q[0]), fmaxf(fabsf(q[1]), fabsf(q[2])));
            if (pm > p_max) p_max = pm;
            if (q[3] > w_max) w_max = q[3];
        }
        int pe = 0, we = 0, do_scale = 0;
        if ((p_max > 0.0f && (p_max < 1.0e-8f || p_max > 1.0e8f)) ||
            (w_max < 1.0e-8f || w_max > 1.0e8f)) {
            if (p_max > 0.0f) (void)frexpf(p_max, &pe);
            (void)frexpf(w_max, &we);
            do_scale = 1;
        }
        const float ps = do_scale ? ldexpf(1.0f, -pe) : 1.0f;
        const float ws = do_scale ? ldexpf(1.0f, -we) : 1.0f;
        const float pu_sc = do_scale ? ldexpf(1.0f, pe) : 1.0f;
        const float32x4_t psv = {ps, ps, ps, 1.0f};

        for (uint32_t iv = 0u; iv <= nv; iv++) {
            const float tv = (float)iv / (float)nv;
            const float v = iv == nv ? v1 : fmaf(tv, dv, v0);
            const uint32_t sv = find_knot_span(nvc, pv, v, kvp);
            sv_arr[iv] = sv;
            float dv_b[4][8];
            basis_funs_ders(sv, v, pv, 1u, kvp, dv_b);
            for (uint32_t c = 0u; c <= pv; c++) {
                bv0_arr[(size_t)iv * 8u + c] = dv_b[0][c];
                bv1_arr[(size_t)iv * 8u + c] = dv_b[1][c];
            }
        }

        // Row-precontracted tensor-product evaluation: O(p + q) per vertex!
        for (uint32_t iu = 0u; iu <= nu; iu++) {
            const float tu = (float)iu / (float)nu;
            const float u = iu == nu ? u1 : fmaf(tu, du, u0);
            const uint32_t su = find_knot_span(nuc, pu, u, kup);
            float du_b[4][8];
            basis_funs_ders(su, u, pu, 1u, kup, du_b);

            for (uint32_t col = 0u; col < nvc; col++) {
                float32x4_t r0 = vdupq_n_f32(0.0f);
                float32x4_t ru = vdupq_n_f32(0.0f);
                for (uint32_t i = 0u; i <= pu; i++) {
                    float32x4_t q =
                        vld1q_f32(cp + ((size_t)(su - pu + i) * nvc + col) * 4u);
                    if (do_scale) q = vmulq_f32(q, psv);
                    const float wj = do_scale ? (vgetq_lane_f32(q, 3) * ws)
                                              : vgetq_lane_f32(q, 3);
                    float32x4_t hw = vmulq_n_f32(q, wj);
                    hw = vsetq_lane_f32(wj, hw, 3);
                    r0 = vfmaq_n_f32(r0, hw, du_b[0][i]);
                    ru = vfmaq_n_f32(ru, hw, du_b[1][i]);
                }
                vst1q_f32(row_h0 + (size_t)col * 4u, r0);
                vst1q_f32(row_hu + (size_t)col * 4u, ru);
            }

            for (uint32_t iv = 0u; iv <= nv; iv++) {
                const uint32_t sv = sv_arr[iv];
                const float *b0 = bv0_arr + (size_t)iv * 8u;
                const float *b1 = bv1_arr + (size_t)iv * 8u;
                float32x4_t H00 = vdupq_n_f32(0.0f);
                float32x4_t H10 = vdupq_n_f32(0.0f);
                float32x4_t H01 = vdupq_n_f32(0.0f);
                for (uint32_t c = 0u; c <= pv; c++) {
                    const uint32_t col = sv - pv + c;
                    const float32x4_t r0 = vld1q_f32(row_h0 + (size_t)col * 4u);
                    const float32x4_t ru = vld1q_f32(row_hu + (size_t)col * 4u);
                    H00 = vfmaq_n_f32(H00, r0, b0[c]);
                    H10 = vfmaq_n_f32(H10, ru, b0[c]);
                    H01 = vfmaq_n_f32(H01, r0, b1[c]);
                }
                float a00[4], a10[4], a01[4];
                vst1q_f32(a00, H00);
                vst1q_f32(a10, H10);
                vst1q_f32(a01, H01);
                const float w00 = a00[3];
                const cv3 sn = v3_make(a00[0] / w00, a00[1] / w00, a00[2] / w00);
                const cv3 sun = v3_make(fmaf(-a10[3], sn.x, a10[0]) / w00,
                                        fmaf(-a10[3], sn.y, a10[1]) / w00,
                                        fmaf(-a10[3], sn.z, a10[2]) / w00);
                const cv3 svn = v3_make(fmaf(-a01[3], sn.x, a01[0]) / w00,
                                        fmaf(-a01[3], sn.y, a01[1]) / w00,
                                        fmaf(-a01[3], sn.z, a01[2]) / w00);
                const cv3 pos = do_scale ? v3_sc(sn, pu_sc) : sn;
                const cv3 nhat = v3_normalize_safe(v3_cross(sun, svn), NULL);
                if (!v3_isfinite(pos) || !v3_isfinite(nhat)) fl |= CAD_ST_NONFIN;
                const uint32_t vid = vb + iu * nv1 + iv;
                float *vo = j->verts_out + (size_t)vid * 4u;
                float *no = j->normals_out + (size_t)vid * 4u;
                vo[0] = pos.x; vo[1] = pos.y; vo[2] = pos.z; vo[3] = 0.0f;
                no[0] = nhat.x; no[1] = nhat.y; no[2] = nhat.z; no[3] = 0.0f;
                if (j->uvs_out != NULL) {
                    const float tv = (float)iv / (float)nv;
                    const float v = iv == nv ? v1 : fmaf(tv, dv, v0);
                    j->uvs_out[(size_t)vid * 2u + 0u] = u;
                    j->uvs_out[(size_t)vid * 2u + 1u] = v;
                }
            }
        }

        // Emit CCW triangle indices matching outward normal (S_u x S_v).
        uint32_t *idx_dst = j->indices_out + (size_t)tb * 3u;
        uint32_t t = 0u;
        for (uint32_t iu = 0u; iu < nu; iu++) {
            const uint32_t r0 = vb + iu * nv1;
            const uint32_t r1 = r0 + nv1;
            for (uint32_t iv = 0u; iv < nv; iv++) {
                const uint32_t i00 = r0 + iv;
                const uint32_t i01 = r0 + iv + 1u;
                const uint32_t i10 = r1 + iv;
                const uint32_t i11 = r1 + iv + 1u;
                idx_dst[t * 3u + 0u] = i00;
                idx_dst[t * 3u + 1u] = i10;
                idx_dst[t * 3u + 2u] = i11;
                t++;
                idx_dst[t * 3u + 0u] = i00;
                idx_dst[t * 3u + 1u] = i11;
                idx_dst[t * 3u + 2u] = i01;
                t++;
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

bm_status bm_cpu_cad_surf_tessellate_f32(
    const bm_cad_tess_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, float *verts_out, float *normals_out, float *uvs_out,
    uint32_t *indices_out, uint32_t *patch_divs_out, uint32_t *counts_out,
    const bm_cad_params *params, bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ctrl == NULL || knots_u == NULL || knots_v == NULL ||
        verts_out == NULL || normals_out == NULL || indices_out == NULL ||
        counts_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_tess_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_patches;
    const cad_host_range outs[6] = {
        {verts_out, (size_t)desc->max_verts * 16u},
        {normals_out, (size_t)desc->max_verts * 16u},
        {uvs_out, uvs_out ? (size_t)desc->max_verts * 8u : 0u},
        {indices_out, (size_t)desc->max_tris * 12u},
        {patch_divs_out, patch_divs_out ? (size_t)desc->n_patches * 8u : 0u},
        {counts_out, 8u}};
    const cad_host_range ins[3] = {
        {ctrl, (size_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16u},
        {knots_u, nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4u},
        {knots_v, nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4u}};
    if (check_host_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    st = bm_cad_validate_patches(desc->n_patches, desc->nu_ctrl, desc->nv_ctrl,
                                 desc->deg_u, desc->deg_v, desc->flags, ctrl,
                                 knots_u, knots_v);
    if (st != BM_OK) return st;

    const uint32_t np = desc->n_patches;
    uint32_t *meta = (uint32_t *)malloc((size_t)np * 4u * sizeof(uint32_t));
    if (meta == NULL) return BM_ERR_MEMORY;
    uint32_t *nu_arr = meta;
    uint32_t *nv_arr = meta + np;
    uint32_t *v_off = meta + (size_t)np * 2u;
    uint32_t *t_off = meta + (size_t)np * 3u;

    const uint32_t min_d = desc->min_div == 0u ? 2u : desc->min_div;
    const uint32_t max_d = desc->max_div == 0u ? 256u : desc->max_div;
    const uint32_t nt = resolve_threads(params, (uint64_t)np * 65536u);
    uint32_t chunks = np < (uint32_t)BM_POOL_MAX_CHUNKS ? np : (uint32_t)BM_POOL_MAX_CHUNKS;
    if (chunks == 0u) chunks = 1u;

    tess_job_s job = {desc,   ctrl,       knots_u,   knots_v,   nu_arr,
                      nv_arr, v_off,      t_off,     verts_out, normals_out,
                      uvs_out, indices_out, min_d,   max_d,     0u};
    if (nt <= 1u || chunks <= 1u) tess_measure_worker(&job, 0u, 1u);
    else bm_pool_run(tess_measure_worker, &job, nt, chunks);
    st = flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
    if (st != BM_OK) {
        free(meta);
        return st;
    }

    uint64_t tot_v = 0ull, tot_t = 0ull;
    for (uint32_t p = 0u; p < np; p++) {
        v_off[p] = (uint32_t)tot_v;
        t_off[p] = (uint32_t)tot_t;
        if (patch_divs_out != NULL) {
            patch_divs_out[(size_t)p * 2u + 0u] = nu_arr[p];
            patch_divs_out[(size_t)p * 2u + 1u] = nv_arr[p];
        }
        tot_v += (uint64_t)(nu_arr[p] + 1u) * (uint64_t)(nv_arr[p] + 1u);
        tot_t += 2ull * (uint64_t)nu_arr[p] * (uint64_t)nv_arr[p];
    }
    counts_out[0] = (tot_v <= UINT32_MAX) ? (uint32_t)tot_v : UINT32_MAX;
    counts_out[1] = (tot_t <= UINT32_MAX) ? (uint32_t)tot_t : UINT32_MAX;
    if (tot_v > (uint64_t)desc->max_verts || tot_t > (uint64_t)desc->max_tris) {
        free(meta);
        return BM_ERR_RANGE;
    }

    if (nt <= 1u || chunks <= 1u) tess_emit_worker(&job, 0u, 1u);
    else bm_pool_run(tess_emit_worker, &job, nt, chunks);
    st = flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
    free(meta);
    if (st != BM_OK) return st;

    if (info != NULL) {
        info->cpu_items = np;
        info->total_verts = (uint32_t)tot_v;
        info->total_tris = (uint32_t)tot_t;
        host_vec4_stats(verts_out, (uint32_t)tot_v, &info->output_rms,
                        &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Damped Newton Closest-Point Projection onto NURBS Surfaces
// ---------------------------------------------------------------------------

typedef struct cad_aabb_s {
    float bmin[3];
    float pad0;
    float bmax[3];
    float pad1;
} cad_aabb_s;

typedef struct cad_seed_pt_s {
    float x, y, z;
    float u, v;
    float pad;
} cad_seed_pt_s;

static inline float aabb_point_d2_scaled(const cad_aabb_s *box, cv3 q, float sc)
{
    const float dx = fmaxf(fmaxf(box->bmin[0] * sc - q.x, 0.0f),
                           q.x - box->bmax[0] * sc);
    const float dy = fmaxf(fmaxf(box->bmin[1] * sc - q.y, 0.0f),
                           q.y - box->bmax[1] * sc);
    const float dz = fmaxf(fmaxf(box->bmin[2] * sc - q.z, 0.0f),
                           q.z - box->bmax[2] * sc);
    return fmaf(dz, dz, fmaf(dy, dy, dx * dx));
}

static void precompute_cp_seeds(uint32_t np, uint32_t nuc, uint32_t nvc,
                                uint32_t pu, uint32_t pv, uint32_t flags,
                                const float *ctrl, const float *ku,
                                const float *kv, uint32_t sg,
                                cad_aabb_s *aabbs, cad_seed_pt_s *seeds,
                                uint32_t *st_flags)
{
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    const uint32_t sg2 = sg * sg;

    for (uint32_t p = 0u; p < np; p++) {
        const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
        float bx0 = cp[0], by0 = cp[1], bz0 = cp[2];
        float bx1 = bx0, by1 = by0, bz1 = bz0;
        for (uint32_t k = 1u; k < nuc * nvc; k++) {
            const float *q = cp + (size_t)k * 4u;
            if (q[0] < bx0) bx0 = q[0];
            if (q[1] < by0) by0 = q[1];
            if (q[2] < bz0) bz0 = q[2];
            if (q[0] > bx1) bx1 = q[0];
            if (q[1] > by1) by1 = q[1];
            if (q[2] > bz1) bz1 = q[2];
        }
        aabbs[p].bmin[0] = bx0; aabbs[p].bmin[1] = by0; aabbs[p].bmin[2] = bz0;
        aabbs[p].pad0 = 0.0f;
        aabbs[p].bmax[0] = bx1; aabbs[p].bmax[1] = by1; aabbs[p].bmax[2] = bz1;
        aabbs[p].pad1 = 0.0f;

        const float *kup = shared_k ? ku : (ku + (size_t)p * nku);
        const float *kvp = shared_k ? kv : (kv + (size_t)p * nkv);
        const float u0 = kup[pu], u1 = kup[nuc];
        const float v0 = kvp[pv], v1 = kvp[nvc];
        const float du = u1 - u0;
        const float dv = v1 - v0;
        cad_seed_pt_s *sp = seeds + (size_t)p * sg2;
        for (uint32_t iu = 0u; iu < sg; iu++) {
            const float tu = ((float)iu + 0.5f) / (float)sg;
            const float u = fmaf(tu, du, u0);
            for (uint32_t iv = 0u; iv < sg; iv++) {
                const float tv = ((float)iv + 0.5f) / (float)sg;
                const float v = fmaf(tv, dv, v0);
                surf_eval_res r;
                eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 0u, 0, 0, 0,
                              &r, st_flags);
                cad_seed_pt_s *s = &sp[iu * sg + iv];
                s->x = r.pos.x; s->y = r.pos.y; s->z = r.pos.z;
                s->u = u; s->v = v; s->pad = 0.0f;
            }
        }
    }
}

// Active-set damped 2x2 Newton-Raphson with SPD exact Hessian + Gauss-Newton
// fallback and Armijo backtracking line search.
static void newton_refine_cp(uint32_t nuc, uint32_t nvc, uint32_t pu,
                             uint32_t pv, const float *cp, const float *kup,
                             const float *kvp, cv3 q_raw, float q_sc,
                             float u_init, float v_init, uint32_t max_iters,
                             float tol, float *u_io, float *v_io,
                             cv3 *pos_out, cv3 *nrm_out, float *d2_sc_out,
                             float *raw_g_out, uint32_t *iters_out,
                             uint32_t *st_flags)
{
    const float umin = kup[pu], umax = kup[nuc];
    const float vmin = kvp[pv], vmax = kvp[nvc];
    const float du_dom = umax - umin;
    const float dv_dom = vmax - vmin;
    const cv3 q = v3_sc(q_raw, q_sc);

    float u = clampf_cad(u_init, umin, umax);
    float v = clampf_cad(v_init, vmin, vmax);
    surf_eval_res ev;
    eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 2u, 1, 0, 0, &ev,
                  st_flags);
    cv3 r = v3_sub(v3_sc(ev.pos, q_sc), q);
    float d2 = v3_dot(r, r);
    uint32_t it = 0u;

    for (; it < max_iters; it++) {
        const cv3 su = v3_sc(ev.du, q_sc);
        const cv3 sv = v3_sc(ev.dv, q_sc);
        const cv3 suu = v3_sc(ev.duu, q_sc);
        const cv3 suv = v3_sc(ev.duv, q_sc);
        const cv3 svv = v3_sc(ev.dvv, q_sc);

        const float gu = v3_dot(r, su);
        const float gv = v3_dot(r, sv);
        const float Guu = v3_dot(su, su);
        const float Guv = v3_dot(su, sv);
        const float Gvv = v3_dot(sv, sv);
        const float trG = Guu + Gvv;

        // Active-set KKT boundary conditions:
        const int fix_u = ((u <= umin && gu >= 0.0f) || (u >= umax && gu <= 0.0f));
        const int fix_v = ((v <= vmin && gv >= 0.0f) || (v >= vmax && gv <= 0.0f));
        const float eff_gu = fix_u ? 0.0f : gu;
        const float eff_gv = fix_v ? 0.0f : gv;
        const float g_norm = norm2_safe(eff_gu, eff_gv);
        const float r_norm = sqrtf(d2);
        const float g_scale = fmaxf(1.0f, r_norm * sqrtf(fmaxf(trG, 1.0e-30f)));
        if (g_norm <= tol * 0.1f * g_scale || (fix_u && fix_v)) break;

        float du_step = 0.0f, dv_step = 0.0f;
        const float Huu = Guu + v3_dot(r, suu);
        const float Huv = Guv + v3_dot(r, suv);
        const float Hvv = Gvv + v3_dot(r, svv);

        if (fix_u) {
            const float denom =
                (Hvv > 1.0e-6f * trG) ? Hvv : (Gvv + 1.0e-6f * trG + 1.0e-30f);
            dv_step = -gv / denom;
        } else if (fix_v) {
            const float denom =
                (Huu > 1.0e-6f * trG) ? Huu : (Guu + 1.0e-6f * trG + 1.0e-30f);
            du_step = -gu / denom;
        } else {
            const float detH = fmaf(Huu, Hvv, -(Huv * Huv));
            if (Huu > 1.0e-6f * trG && Hvv > 1.0e-6f * trG &&
                detH > 1.0e-10f * trG * trG) {
                du_step = -(fmaf(Hvv, gu, -(Huv * gv))) / detH;
                dv_step = -(fmaf(Huu, gv, -(Huv * gu))) / detH;
            } else {
                const float damp = 1.0e-6f * trG + 1.0e-30f;
                const float a00 = Guu + damp;
                const float a11 = Gvv + damp;
                const float detG = fmaf(a00, a11, -(Guv * Guv));
                if (detG > 0.0f) {
                    du_step = -(fmaf(a11, gu, -(Guv * gv))) / detG;
                    dv_step = -(fmaf(a00, gv, -(Guv * gu))) / detG;
                } else {
                    du_step = -gu / (trG + 1.0e-30f);
                    dv_step = -gv / (trG + 1.0e-30f);
                }
            }
            if (fmaf(gu, du_step, gv * dv_step) >= 0.0f) {
                const float damp = 1.0e-4f * trG + 1.0e-30f;
                const float a00 = Guu + damp, a11 = Gvv + damp;
                const float detG = fmaf(a00, a11, -(Guv * Guv));
                if (detG > 0.0f) {
                    du_step = -(fmaf(a11, gu, -(Guv * gv))) / detG;
                    dv_step = -(fmaf(a00, gv, -(Guv * gu))) / detG;
                }
            }
        }

        // Clamp step to half-domain to prevent wild overshoot across folds.
        const float max_u = 0.5f * du_dom;
        const float max_v = 0.5f * dv_dom;
        du_step = clampf_cad(du_step, -max_u, max_u);
        dv_step = clampf_cad(dv_step, -max_v, max_v);

        // Projected backtracking line search (also accepts gradient-reducing
        // full Newton polish steps at the float32 quadratic distance plateau).
        float alpha = 1.0f;
        int accepted = 0;
        float nu = u, nv = v, nd2 = d2;
        surf_eval_res nev = ev;
        cv3 nr = r;
        for (int ls = 0; ls < 8; ls++) {
            nu = clampf_cad(fmaf(alpha, du_step, u), umin, umax);
            nv = clampf_cad(fmaf(alpha, dv_step, v), vmin, vmax);
            if (nu == u && nv == v) break;
            eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, nu, nv, 2u, 1, 0, 0,
                          &nev, st_flags);
            nr = v3_sub(v3_sc(nev.pos, q_sc), q);
            nd2 = v3_dot(nr, nr);
            if (nd2 <= d2) {
                accepted = 1;
                break;
            }
            if (ls == 0 && nd2 <= d2 * (1.0f + 4.0e-6f) + 1.0e-12f) {
                const float ngu = v3_dot(nr, v3_sc(nev.du, q_sc));
                const float ngv = v3_dot(nr, v3_sc(nev.dv, q_sc));
                const int nfu =
                    ((nu <= umin && ngu >= 0.0f) || (nu >= umax && ngu <= 0.0f));
                const int nfv =
                    ((nv <= vmin && ngv >= 0.0f) || (nv >= vmax && ngv <= 0.0f));
                const float ngn = norm2_safe(nfu ? 0.0f : ngu, nfv ? 0.0f : ngv);
                if (ngn < 0.75f * g_norm) {
                    accepted = 1;
                    break;
                }
            }
            alpha *= 0.5f;
        }
        if (!accepted) break;
        const float step_u = fabsf(nu - u);
        const float step_v = fabsf(nv - v);
        u = nu;
        v = nv;
        ev = nev;
        r = nr;
        d2 = nd2;
        if (step_u <= tol * 0.1f * du_dom && step_v <= tol * 0.1f * dv_dom &&
            g_norm <= tol * g_scale) {
            it++;
            break;
        }
    }

    const cv3 su_f = v3_sc(ev.du, q_sc);
    const cv3 sv_f = v3_sc(ev.dv, q_sc);
    const float tg_f = v3_dot(su_f, su_f) + v3_dot(sv_f, sv_f);
    *u_io = u;
    *v_io = v;
    *pos_out = ev.pos;
    *nrm_out = ev.normal;
    *d2_sc_out = d2;
    *raw_g_out = norm2_safe(v3_dot(r, su_f), v3_dot(r, sv_f)) /
                 sqrtf(fmaxf(tg_f, 1.0e-30f));
    *iters_out = it;
}

typedef struct cp_job_s {
    const bm_cad_closest_desc *desc;
    const float *ctrl;
    const float *ku;
    const float *kv;
    const float *queries;
    const uint32_t *patch_ids;
    const cad_aabb_s *aabbs;
    const cad_seed_pt_s *seeds;
    uint32_t sg;
    uint32_t max_iters;
    float tol;
    float *uv_out;
    float *pos_out;
    float *normal_out;
    uint32_t *patch_out;
    uint32_t *iters_out;
    uint32_t lo;
    uint32_t hi;
    _Atomic uint32_t flags;
    _Atomic uint32_t conv_cnt;
} cp_job_s;

static void cp_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    cp_job_s *j = (cp_job_s *)vctx;
    const uint32_t total = j->hi - j->lo;
    const uint32_t a = j->lo + (uint32_t)((uint64_t)total * idx / chunks);
    const uint32_t b = j->lo + (uint32_t)((uint64_t)total * (idx + 1u) / chunks);
    const uint32_t np = j->desc->n_patches;
    const uint32_t nuc = j->desc->nu_ctrl;
    const uint32_t nvc = j->desc->nv_ctrl;
    const uint32_t pu = j->desc->deg_u;
    const uint32_t pv = j->desc->deg_v;
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    const uint32_t sg = j->sg;
    const uint32_t sg2 = sg * sg;
    uint32_t fl = 0u;
    uint32_t conv = 0u;

    for (uint32_t k = a; k < b; k++) {
        const float *qp = j->queries + (size_t)k * 4u;
        const cv3 q_raw = v3_make(qp[0], qp[1], qp[2]);
        if (!v3_isfinite(q_raw)) {
            fl |= CAD_ST_NONFIN;
            continue;
        }
        uint32_t p_start = 0u, p_end = np;
        if (j->patch_ids != NULL) {
            const uint32_t pid = j->patch_ids[k];
            if (pid >= np) {
                fl |= CAD_ST_RANGE;
                continue;
            }
            p_start = pid;
            p_end = pid + 1u;
        }

        // Compute power-of-two scaling from query + patch AABBs for extreme range.
        float smax = v3_maxabs(q_raw);
        for (uint32_t p = p_start; p < p_end; p++) {
            const cad_aabb_s *bx = &j->aabbs[p];
            for (int c = 0; c < 3; c++) {
                const float am = fmaxf(fabsf(bx->bmin[c]), fabsf(bx->bmax[c]));
                if (am > smax) smax = am;
            }
        }
        int qe = 0;
        float q_sc = 1.0f;
        if (smax > 0.0f && (smax < 1.0e-8f || smax > 1.0e8f)) {
            (void)frexpf(smax, &qe);
            q_sc = ldexpf(1.0f, -qe);
        }
        const cv3 qs = v3_sc(q_raw, q_sc);

        // Coarse pass: find best seed per patch + global best seed distance.
        float best_d2 = FLT_MAX;
        float best_g = FLT_MAX;
        uint32_t best_p = p_start;
        float best_u = 0.0f, best_v = 0.0f;
        cv3 best_pos = v3_make(0.0f, 0.0f, 0.0f);
        cv3 best_nrm = v3_make(0.0f, 0.0f, 0.0f);
        uint32_t best_it = 0u;

        // First find the single globally closest seed across candidate patches to
        // establish a tight upper bound for convex-hull AABB pruning!
        uint32_t init_p = p_start;
        uint32_t init_s = 0u;
        float init_d2 = FLT_MAX;
        for (uint32_t p = p_start; p < p_end; p++) {
            const float bd2 = aabb_point_d2_scaled(&j->aabbs[p], qs, q_sc);
            if (bd2 >= init_d2) continue;
            const cad_seed_pt_s *sp = j->seeds + (size_t)p * sg2;
            for (uint32_t s = 0u; s < sg2; s++) {
                const float dx = sp[s].x * q_sc - qs.x;
                const float dy = sp[s].y * q_sc - qs.y;
                const float dz = sp[s].z * q_sc - qs.z;
                const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                if (d2 < init_d2) {
                    init_d2 = d2;
                    init_p = p;
                    init_s = s;
                }
            }
        }

        // Refine the global-best seed first to tighten best_d2 immediately!
        {
            const float *cp = j->ctrl + (size_t)init_p * nuc * nvc * 4u;
            const float *kup = shared_k ? j->ku : (j->ku + (size_t)init_p * nku);
            const float *kvp = shared_k ? j->kv : (j->kv + (size_t)init_p * nkv);
            const cad_seed_pt_s *sp = j->seeds + (size_t)init_p * sg2;
            newton_refine_cp(nuc, nvc, pu, pv, cp, kup, kvp, q_raw, q_sc,
                             sp[init_s].u, sp[init_s].v, j->max_iters, j->tol,
                             &best_u, &best_v, &best_pos, &best_nrm, &best_d2,
                             &best_g, &best_it, &fl);
            best_p = init_p;
        }

        // Now check every non-pruned patch (and on single-patch / wavy surfaces,
        // also refine the best distinct local-minimum seed on init_p!).
        for (uint32_t p = p_start; p < p_end; p++) {
            const float bd2 = aabb_point_d2_scaled(&j->aabbs[p], qs, q_sc);
            if (bd2 > best_d2 * (1.0f + 1.0e-5f)) continue;
            const float *cp = j->ctrl + (size_t)p * nuc * nvc * 4u;
            const float *kup = shared_k ? j->ku : (j->ku + (size_t)p * nku);
            const float *kvp = shared_k ? j->kv : (j->kv + (size_t)p * nkv);
            const cad_seed_pt_s *sp = j->seeds + (size_t)p * sg2;

            // Pick up to 2 well-separated best seeds on patch p.
            uint32_t s0 = 0u, s1 = BM_CAD_INVALID;
            float d0 = FLT_MAX, d1 = FLT_MAX;
            for (uint32_t s = 0u; s < sg2; s++) {
                const float dx = sp[s].x * q_sc - qs.x;
                const float dy = sp[s].y * q_sc - qs.y;
                const float dz = sp[s].z * q_sc - qs.z;
                const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                if (d2 < d0) {
                    d0 = d2;
                    s0 = s;
                }
            }
            const int i0 = (int)(s0 / sg), j0 = (int)(s0 % sg);
            for (uint32_t s = 0u; s < sg2; s++) {
                const int is = (int)(s / sg), js = (int)(s % sg);
                if (abs(is - i0) <= 1 && abs(js - j0) <= 1) continue;
                const float dx = sp[s].x * q_sc - qs.x;
                const float dy = sp[s].y * q_sc - qs.y;
                const float dz = sp[s].z * q_sc - qs.z;
                const float d2 = fmaf(dz, dz, fmaf(dy, dy, dx * dx));
                if (d2 < d1) {
                    d1 = d2;
                    s1 = s;
                }
            }

            const uint32_t cands[2] = {s0, s1};
            for (int ci = 0; ci < 2; ci++) {
                const uint32_t cs = cands[ci];
                if (cs == BM_CAD_INVALID) continue;
                if (p == init_p && cs == init_s) continue;
                float cu, cv, cd2, cg;
                cv3 cpos, cnrm;
                uint32_t cit;
                newton_refine_cp(nuc, nvc, pu, pv, cp, kup, kvp, q_raw, q_sc,
                                 sp[cs].u, sp[cs].v, j->max_iters, j->tol, &cu,
                                 &cv, &cpos, &cnrm, &cd2, &cg, &cit, &fl);
                const float tie_eps = 1.0e-6f * fmaxf(best_d2, 1.0e-12f);
                if (cd2 < best_d2 - tie_eps ||
                    (fabsf(cd2 - best_d2) <= tie_eps && cg < best_g)) {
                    best_d2 = cd2;
                    best_g = cg;
                    best_p = p;
                    best_u = cu;
                    best_v = cv;
                    best_pos = cpos;
                    best_nrm = cnrm;
                    best_it = cit;
                }
            }
        }

        const float dist = (q_sc != 1.0f) ? ldexpf(sqrtf(best_d2), qe) : sqrtf(best_d2);
        if (!isfinite(dist) || !v3_isfinite(best_pos)) fl |= CAD_ST_NONFIN;
        j->uv_out[(size_t)k * 2u + 0u] = best_u;
        j->uv_out[(size_t)k * 2u + 1u] = best_v;
        float *po = j->pos_out + (size_t)k * 4u;
        po[0] = best_pos.x; po[1] = best_pos.y; po[2] = best_pos.z; po[3] = dist;
        if (j->normal_out != NULL) {
            float *no = j->normal_out + (size_t)k * 4u;
            no[0] = best_nrm.x; no[1] = best_nrm.y; no[2] = best_nrm.z; no[3] = 0.0f;
        }
        if (j->patch_out != NULL) j->patch_out[k] = best_p;
        if (j->iters_out != NULL) j->iters_out[k] = best_it;
        if (best_it < j->max_iters) conv++;
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
    if (conv > 0u) {
        atomic_fetch_add_explicit(&j->conv_cnt, conv, memory_order_relaxed);
    }
}

HIDDEN bm_status bm_cad_cpu_closest_point_range(
    const bm_cad_closest_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *queries, const uint32_t *patch_ids,
    uint32_t lo, uint32_t hi, float *uv_out, float *pos_out, float *normal_out,
    uint32_t *patch_out, uint32_t *iters_out, uint32_t threads,
    uint32_t *conv_out)
{
    if (hi <= lo) {
        if (conv_out != NULL) *conv_out = 0u;
        return BM_OK;
    }
    const uint32_t sg = desc->seed_grid == 0u ? 5u : desc->seed_grid;
    const uint32_t max_it = desc->max_iters == 0u ? 20u : desc->max_iters;
    const float tol = desc->tol == 0.0f ? 1.0e-6f : desc->tol;
    const size_t np = desc->n_patches;

    cad_aabb_s *aabbs = (cad_aabb_s *)malloc(np * sizeof(cad_aabb_s));
    cad_seed_pt_s *seeds =
        (cad_seed_pt_s *)malloc(np * (size_t)sg * sg * sizeof(cad_seed_pt_s));
    if (aabbs == NULL || seeds == NULL) {
        free(aabbs);
        free(seeds);
        return BM_ERR_MEMORY;
    }
    uint32_t pre_fl = 0u;
    precompute_cp_seeds(desc->n_patches, desc->nu_ctrl, desc->nv_ctrl,
                        desc->deg_u, desc->deg_v, desc->flags, ctrl, knots_u,
                        knots_v, sg, aabbs, seeds, &pre_fl);
    bm_status st = flags_to_status(pre_fl);
    if (st != BM_OK) {
        free(aabbs);
        free(seeds);
        return st;
    }

    cp_job_s job = {desc,       ctrl,      knots_u, knots_v, queries, patch_ids,
                    aabbs,      seeds,     sg,      max_it,  tol,     uv_out,
                    pos_out,    normal_out, patch_out, iters_out, lo, hi, 0u, 0u};
    const uint32_t cnt = hi - lo;
    uint32_t chunks = bm_linalg_chunks_for((size_t)cnt * 1024u, threads);
    if (chunks > cnt) chunks = cnt;
    if (chunks == 0u) chunks = 1u;
    if (threads <= 1u || chunks <= 1u) cp_worker(&job, 0u, 1u);
    else bm_pool_run(cp_worker, &job, threads, chunks);

    free(aabbs);
    free(seeds);
    if (conv_out != NULL) {
        *conv_out = atomic_load_explicit(&job.conv_cnt, memory_order_relaxed);
    }
    return flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
}

bm_status bm_cpu_cad_closest_point_f32(
    const bm_cad_closest_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *queries, const uint32_t *patch_ids,
    float *uv_out, float *pos_out, float *normal_out, uint32_t *patch_out,
    uint32_t *iters_out, const bm_cad_params *params, bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ctrl == NULL || knots_u == NULL || knots_v == NULL ||
        queries == NULL || uv_out == NULL || pos_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_closest_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nq = desc->n_queries;
    const size_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_patches;
    const cad_host_range outs[5] = {
        {uv_out, nq * 8u},
        {pos_out, nq * 16u},
        {normal_out, normal_out ? nq * 16u : 0u},
        {patch_out, patch_out ? nq * 4u : 0u},
        {iters_out, iters_out ? nq * 4u : 0u}};
    const cad_host_range ins[5] = {
        {ctrl, (size_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16u},
        {knots_u, nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4u},
        {knots_v, nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4u},
        {queries, nq * 16u},
        {patch_ids, patch_ids ? nq * 4u : 0u}};
    if (check_host_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    uint32_t fl = validate_ctrl(desc->n_patches * desc->nu_ctrl * desc->nv_ctrl, ctrl);
    const uint32_t nku = desc->nu_ctrl + desc->deg_u + 1u;
    const uint32_t nkv = desc->nv_ctrl + desc->deg_v + 1u;
    for (uint32_t p = 0u; p < (uint32_t)nk_sets; p++) {
        fl |= validate_knots(desc->nu_ctrl, desc->deg_u, knots_u + (size_t)p * nku);
        fl |= validate_knots(desc->nv_ctrl, desc->deg_v, knots_v + (size_t)p * nkv);
    }
    for (uint32_t k = 0u; k < desc->n_queries; k++) {
        const float *q = queries + (size_t)k * 4u;
        if (!isfinite(q[0]) || !isfinite(q[1]) || !isfinite(q[2])) {
            fl |= CAD_ST_NONFIN;
        }
    }
    st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_queries * desc->n_patches * 64u);
    uint32_t conv = 0u;
    st = bm_cad_cpu_closest_point_range(
        desc, ctrl, knots_u, knots_v, queries, patch_ids, 0u, desc->n_queries,
        uv_out, pos_out, normal_out, patch_out, iters_out, nt, &conv);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = desc->n_queries;
        info->hit_or_conv_count = conv;
        host_vec4_stats(pos_out, desc->n_queries, &info->output_rms,
                        &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Direct Analytical Ray-NURBS Surface Intersection
// ---------------------------------------------------------------------------

typedef struct cad_subbox_s {
    float bmin[3];
    float u_mid;
    float bmax[3];
    float v_mid;
} cad_subbox_s;

typedef struct cad_bvh_node_s {
    float lmin[3];
    uint32_t left;
    float lmax[3];
    uint32_t lcount;
    float rmin[3];
    uint32_t right;
    float rmax[3];
    uint32_t rcount;
} cad_bvh_node_s;

static inline int ray_box_hit_safe(cv3 org, cv3 dir, float tmin, float tmax,
                                   const float bmin[3], const float bmax[3],
                                   float *t_enter_out)
{
    float t0 = tmin;
    float t1 = tmax;
    const float o[3] = {org.x, org.y, org.z};
    const float d[3] = {dir.x, dir.y, dir.z};
    for (int a = 0; a < 3; a++) {
        if (d[a] == 0.0f) {
            if (o[a] < bmin[a] || o[a] > bmax[a]) return 0;
            continue;
        }
        const float ta = (bmin[a] - o[a]) / d[a];
        const float tb = (bmax[a] - o[a]) / d[a];
        const float tn = ta < tb ? ta : tb;
        float tf = ta < tb ? tb : ta;
        tf = tf * (tf < 0.0f ? (1.0f - CAD_SLAB_EPS) : (1.0f + CAD_SLAB_EPS));
        if (tn > t0) t0 = tn;
        if (tf < t1) t1 = tf;
        if (t0 > t1) return 0;
    }
    if (t_enter_out != NULL) *t_enter_out = t0;
    return 1;
}

static void build_patch_bvh_rec(uint32_t *order, const cad_aabb_s *boxes,
                                uint32_t lo, uint32_t hi,
                                cad_bvh_node_s *nodes, uint32_t *n_nodes,
                                uint32_t node_idx)
{
    const uint32_t cnt = hi - lo;
    if (cnt <= 2u) {
        cad_bvh_node_s *nd = &nodes[node_idx];
        const uint32_t p0 = order[lo];
        memcpy(nd->lmin, boxes[p0].bmin, 12u);
        memcpy(nd->lmax, boxes[p0].bmax, 12u);
        nd->left = p0;
        nd->lcount = 1u;
        if (cnt == 2u) {
            const uint32_t p1 = order[lo + 1u];
            memcpy(nd->rmin, boxes[p1].bmin, 12u);
            memcpy(nd->rmax, boxes[p1].bmax, 12u);
            nd->right = p1;
            nd->rcount = 1u;
        } else {
            nd->rmin[0] = nd->rmin[1] = nd->rmin[2] = FLT_MAX;
            nd->rmax[0] = nd->rmax[1] = nd->rmax[2] = -FLT_MAX;
            nd->right = BM_CAD_INVALID;
            nd->rcount = 0u;
        }
        return;
    }

    float cmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float cmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t i = lo; i < hi; i++) {
        const cad_aabb_s *b = &boxes[order[i]];
        for (int a = 0; a < 3; a++) {
            const float c = 0.5f * (b->bmin[a] + b->bmax[a]);
            if (c < cmin[a]) cmin[a] = c;
            if (c > cmax[a]) cmax[a] = c;
        }
    }
    int axis = 0;
    float ext = cmax[0] - cmin[0];
    if (cmax[1] - cmin[1] > ext) { axis = 1; ext = cmax[1] - cmin[1]; }
    if (cmax[2] - cmin[2] > ext) { axis = 2; ext = cmax[2] - cmin[2]; }

    const float pivot = 0.5f * (cmin[axis] + cmax[axis]);
    uint32_t mid = lo;
    if (ext > 0.0f) {
        uint32_t i = lo, j = hi;
        while (i < j) {
            const cad_aabb_s *b = &boxes[order[i]];
            if (0.5f * (b->bmin[axis] + b->bmax[axis]) < pivot) {
                i++;
            } else {
                j--;
                const uint32_t tmp = order[i];
                order[i] = order[j];
                order[j] = tmp;
            }
        }
        mid = i;
    }
    if (mid == lo || mid == hi || mid - lo < (cnt >> 2) ||
        hi - mid < (cnt >> 2)) {
        mid = lo + (cnt >> 1);
    }

    float lbmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float lbmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t i = lo; i < mid; i++) {
        const cad_aabb_s *b = &boxes[order[i]];
        for (int a = 0; a < 3; a++) {
            if (b->bmin[a] < lbmin[a]) lbmin[a] = b->bmin[a];
            if (b->bmax[a] > lbmax[a]) lbmax[a] = b->bmax[a];
        }
    }
    float rbmin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float rbmax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (uint32_t i = mid; i < hi; i++) {
        const cad_aabb_s *b = &boxes[order[i]];
        for (int a = 0; a < 3; a++) {
            if (b->bmin[a] < rbmin[a]) rbmin[a] = b->bmin[a];
            if (b->bmax[a] > rbmax[a]) rbmax[a] = b->bmax[a];
        }
    }

    cad_bvh_node_s *nd = &nodes[node_idx];
    memcpy(nd->lmin, lbmin, 12u);
    memcpy(nd->lmax, lbmax, 12u);
    memcpy(nd->rmin, rbmin, 12u);
    memcpy(nd->rmax, rbmax, 12u);

    if (mid - lo == 1u) {
        nd->left = order[lo];
        nd->lcount = 1u;
    } else {
        const uint32_t lc = (*n_nodes)++;
        nd->left = lc;
        nd->lcount = 0u;
        build_patch_bvh_rec(order, boxes, lo, mid, nodes, n_nodes, lc);
    }
    if (hi - mid == 1u) {
        nd->right = order[mid];
        nd->rcount = 1u;
    } else {
        const uint32_t rc = (*n_nodes)++;
        nd->right = rc;
        nd->rcount = 0u;
        build_patch_bvh_rec(order, boxes, mid, hi, nodes, n_nodes, rc);
    }
}

static void precompute_ray_hierarchy(uint32_t np, uint32_t nuc, uint32_t nvc,
                                     uint32_t pu, uint32_t pv, uint32_t flags,
                                     const float *ctrl, const float *ku,
                                     const float *kv, uint32_t sg,
                                     cad_aabb_s *p_boxes, cad_subbox_s *s_boxes,
                                     uint32_t *st_flags)
{
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    const uint32_t sg2 = sg * sg;

    for (uint32_t p = 0u; p < np; p++) {
        const float *cp = ctrl + (size_t)p * nuc * nvc * 4u;
        float bx0 = cp[0], by0 = cp[1], bz0 = cp[2];
        float bx1 = bx0, by1 = by0, bz1 = bz0;
        for (uint32_t k = 1u; k < nuc * nvc; k++) {
            const float *q = cp + (size_t)k * 4u;
            if (q[0] < bx0) bx0 = q[0];
            if (q[1] < by0) by0 = q[1];
            if (q[2] < bz0) bz0 = q[2];
            if (q[0] > bx1) bx1 = q[0];
            if (q[1] > by1) by1 = q[1];
            if (q[2] > bz1) bz1 = q[2];
        }
        const float ext =
            fmaxf(bx1 - bx0, fmaxf(by1 - by0, bz1 - bz0)) * 1.0e-5f + 1.0e-7f;
        p_boxes[p].bmin[0] = bx0 - ext;
        p_boxes[p].bmin[1] = by0 - ext;
        p_boxes[p].bmin[2] = bz0 - ext;
        p_boxes[p].pad0 = 0.0f;
        p_boxes[p].bmax[0] = bx1 + ext;
        p_boxes[p].bmax[1] = by1 + ext;
        p_boxes[p].bmax[2] = bz1 + ext;
        p_boxes[p].pad1 = 0.0f;

        const float *kup = shared_k ? ku : (ku + (size_t)p * nku);
        const float *kvp = shared_k ? kv : (kv + (size_t)p * nkv);
        const float u0 = kup[pu], u1 = kup[nuc];
        const float v0 = kvp[pv], v1 = kvp[nvc];
        const float hu = (u1 - u0) / (float)sg;
        const float hv = (v1 - v0) / (float)sg;

        cad_subbox_s *sb_p = s_boxes + (size_t)p * sg2;
        for (uint32_t iu = 0u; iu < sg; iu++) {
            const float ua = fmaf((float)iu, hu, u0);
            const float ub = (iu + 1u == sg) ? u1 : fmaf((float)(iu + 1u), hu, u0);
            for (uint32_t iv = 0u; iv < sg; iv++) {
                const float va = fmaf((float)iv, hv, v0);
                const float vb =
                    (iv + 1u == sg) ? v1 : fmaf((float)(iv + 1u), hv, v0);
                float smin[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
                float smax[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
                float m_uu = 0.0f, m_uv = 0.0f, m_vv = 0.0f;
                for (int su = 0; su < 3; su++) {
                    const float u = su == 0 ? ua : (su == 2 ? ub : 0.5f * (ua + ub));
                    for (int sv = 0; sv < 3; sv++) {
                        const float v =
                            sv == 0 ? va : (sv == 2 ? vb : 0.5f * (va + vb));
                        surf_eval_res r;
                        eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 2u,
                                      0, 0, 0, &r, st_flags);
                        if (r.pos.x < smin[0]) smin[0] = r.pos.x;
                        if (r.pos.y < smin[1]) smin[1] = r.pos.y;
                        if (r.pos.z < smin[2]) smin[2] = r.pos.z;
                        if (r.pos.x > smax[0]) smax[0] = r.pos.x;
                        if (r.pos.y > smax[1]) smax[1] = r.pos.y;
                        if (r.pos.z > smax[2]) smax[2] = r.pos.z;
                        const float luu = norm3_safe(r.duu);
                        const float luv = norm3_safe(r.duv);
                        const float lvv = norm3_safe(r.dvv);
                        if (luu > m_uu) m_uu = luu;
                        if (luv > m_uv) m_uv = luv;
                        if (lvv > m_vv) m_vv = lvv;
                    }
                }
                const float pad =
                    0.25f * (hu * hu * m_uu + 2.0f * hu * hv * m_uv +
                             hv * hv * m_vv) +
                    ext;
                cad_subbox_s *sb = &sb_p[iu * sg + iv];
                sb->bmin[0] = fmaxf(p_boxes[p].bmin[0], smin[0] - pad);
                sb->bmin[1] = fmaxf(p_boxes[p].bmin[1], smin[1] - pad);
                sb->bmin[2] = fmaxf(p_boxes[p].bmin[2], smin[2] - pad);
                sb->bmax[0] = fminf(p_boxes[p].bmax[0], smax[0] + pad);
                sb->bmax[1] = fminf(p_boxes[p].bmax[1], smax[1] + pad);
                sb->bmax[2] = fminf(p_boxes[p].bmax[2], smax[2] + pad);
                sb->u_mid = 0.5f * (ua + ub);
                sb->v_mid = 0.5f * (va + vb);
            }
        }
    }
}

// Kajiya / Martin orthogonal-plane 2D Newton-Raphson for direct ray-NURBS hit.
static void ray_nurbs_newton(uint32_t nuc, uint32_t nvc, uint32_t pu,
                             uint32_t pv, const float *cp, const float *kup,
                             const float *kvp, cv3 org, cv3 dir, cv3 d_hat,
                             float d_len, cv3 P1, cv3 P2, float tmin,
                             float u_init, float v_init, uint32_t max_iters,
                             float tol, uint32_t pid, bm_cad_ray_hit *best,
                             float *best_t, uint32_t *st_flags)
{
    const float umin = kup[pu], umax = kup[nuc];
    const float vmin = kvp[pv], vmax = kvp[nvc];
    const float du_dom = umax - umin;
    const float dv_dom = vmax - vmin;

    float u = clampf_cad(u_init, umin, umax);
    float v = clampf_cad(v_init, vmin, vmax);
    surf_eval_res ev;
    eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, u, v, 1u, 1, 0, 0, &ev,
                  st_flags);
    cv3 ds = v3_sub(ev.pos, org);
    float f1 = v3_dot(P1, ds);
    float f2 = v3_dot(P2, ds);
    float err = norm2_safe(f1, f2);
    uint32_t it = 0u;

    for (; it < max_iters; it++) {
        const float s_ref = fmaxf(1.0f, norm3_safe(ev.pos) * 1.0e-3f);
        if (err <= tol * 0.05f * s_ref) break;

        const float j00 = v3_dot(P1, ev.du);
        const float j01 = v3_dot(P1, ev.dv);
        const float j10 = v3_dot(P2, ev.du);
        const float j11 = v3_dot(P2, ev.dv);
        const float det = fmaf(j00, j11, -(j01 * j10));
        const float jnorm2 =
            fmaf(j00, j00, fmaf(j01, j01, fmaf(j10, j10, j11 * j11)));

        float du_step = 0.0f, dv_step = 0.0f;
        if (fabsf(det) > 1.0e-10f * jnorm2 && jnorm2 > 0.0f) {
            du_step = -(fmaf(j11, f1, -(j01 * f2))) / det;
            dv_step = -(fmaf(j00, f2, -(j10 * f1))) / det;
        } else if (jnorm2 > 0.0f) {
            // Damped Levenberg-Marquardt normal equations near grazing silhouette
            const float g0 = fmaf(j00, f1, j10 * f2);
            const float g1 = fmaf(j01, f1, j11 * f2);
            const float lam = 1.0e-6f * jnorm2 + 1.0e-30f;
            const float a00 = fmaf(j00, j00, j10 * j10) + lam;
            const float a01 = fmaf(j00, j01, j10 * j11);
            const float a11 = fmaf(j01, j01, j11 * j11) + lam;
            const float ad = fmaf(a00, a11, -(a01 * a01));
            if (ad > 0.0f) {
                du_step = -(fmaf(a11, g0, -(a01 * g1))) / ad;
                dv_step = -(fmaf(a00, g1, -(a01 * g0))) / ad;
            } else {
                break;
            }
        } else {
            break;
        }

        du_step = clampf_cad(du_step, -0.5f * du_dom, 0.5f * du_dom);
        dv_step = clampf_cad(dv_step, -0.5f * dv_dom, 0.5f * dv_dom);

        float alpha = 1.0f;
        int accepted = 0;
        float nu = u, nv = v, nf1 = f1, nf2 = f2, nerr = err;
        surf_eval_res nev = ev;
        for (int ls = 0; ls < 5; ls++) {
            nu = clampf_cad(fmaf(alpha, du_step, u), umin, umax);
            nv = clampf_cad(fmaf(alpha, dv_step, v), vmin, vmax);
            if (nu == u && nv == v) break;
            eval_surf_one(nuc, nvc, pu, pv, cp, kup, kvp, nu, nv, 1u, 1, 0, 0,
                          &nev, st_flags);
            const cv3 nds = v3_sub(nev.pos, org);
            nf1 = v3_dot(P1, nds);
            nf2 = v3_dot(P2, nds);
            nerr = norm2_safe(nf1, nf2);
            if (nerr < err || ls == 4) {
                accepted = (nerr <= err);
                break;
            }
            alpha *= 0.5f;
        }
        if (!accepted) break;
        const float su_step = fabsf(nu - u);
        const float sv_step = fabsf(nv - v);
        u = nu; v = nv; f1 = nf1; f2 = nf2; err = nerr; ev = nev;
        if (su_step <= 1.0e-7f * du_dom && sv_step <= 1.0e-7f * dv_dom &&
            err <= tol * s_ref) {
            it++;
            break;
        }
    }

    const float s_ref = fmaxf(1.0f, norm3_safe(ev.pos) * 1.0e-3f);
    if (err <= tol * s_ref) {
        const float t_unit = v3_dot(d_hat, v3_sub(ev.pos, org));
        const float t = t_unit / d_len;
        if (isfinite(t) && t >= tmin && t < *best_t) {
            const cv3 ray_pt =
                v3_make(fmaf(t, dir.x, org.x), fmaf(t, dir.y, org.y),
                        fmaf(t, dir.z, org.z));
            const float res3 = norm3_safe(v3_sub(ray_pt, ev.pos));
            if (res3 <= tol * s_ref) {
                *best_t = t;
                best->pos[0] = ev.pos.x;
                best->pos[1] = ev.pos.y;
                best->pos[2] = ev.pos.z;
                best->t = t;
                best->normal[0] = ev.normal.x;
                best->normal[1] = ev.normal.y;
                best->normal[2] = ev.normal.z;
                best->patch = pid;
                best->uv[0] = u;
                best->uv[1] = v;
                best->iters = it;
                best->pad = 0u;
            }
        }
    }
}

typedef struct ray_job_s {
    const bm_cad_ray_desc *desc;
    const float *ctrl;
    const float *ku;
    const float *kv;
    const bm_cad_ray *rays;
    const cad_bvh_node_s *nodes;
    const cad_subbox_s *subboxes;
    uint32_t sg;
    uint32_t max_iters;
    float tol;
    bm_cad_ray_hit *hits_out;
    uint32_t lo;
    uint32_t hi;
    _Atomic uint32_t flags;
    _Atomic uint32_t hit_cnt;
} ray_job_s;

static void ray_test_patch(const ray_job_s *j, uint32_t pid, cv3 org, cv3 dir,
                           cv3 d_hat, float d_len, cv3 P1, cv3 P2, float tmin,
                           bm_cad_ray_hit *best, float *best_t, uint32_t *fl)
{
    const uint32_t nuc = j->desc->nu_ctrl;
    const uint32_t nvc = j->desc->nv_ctrl;
    const uint32_t pu = j->desc->deg_u;
    const uint32_t pv = j->desc->deg_v;
    const uint32_t nku = nuc + pu + 1u;
    const uint32_t nkv = nvc + pv + 1u;
    const int shared_k = (j->desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u;
    const float *cp = j->ctrl + (size_t)pid * nuc * nvc * 4u;
    const float *kup = shared_k ? j->ku : (j->ku + (size_t)pid * nku);
    const float *kvp = shared_k ? j->kv : (j->kv + (size_t)pid * nkv);
    const uint32_t sg2 = j->sg * j->sg;
    const cad_subbox_s *sb_p = j->subboxes + (size_t)pid * sg2;

    // Collect hit sub-patch cells and visit front-to-back so close hits cull far cells.
    uint32_t c_idx[256];
    float c_t[256];
    uint32_t c_cnt = 0u;
    for (uint32_t s = 0u; s < sg2; s++) {
        float te = 0.0f;
        if (ray_box_hit_safe(org, dir, tmin, *best_t, sb_p[s].bmin, sb_p[s].bmax,
                             &te)) {
            uint32_t pos = c_cnt++;
            while (pos > 0u && c_t[pos - 1u] > te) {
                c_t[pos] = c_t[pos - 1u];
                c_idx[pos] = c_idx[pos - 1u];
                pos--;
            }
            c_t[pos] = te;
            c_idx[pos] = s;
        }
    }
    for (uint32_t k = 0u; k < c_cnt; k++) {
        if (c_t[k] > *best_t) break;
        const cad_subbox_s *sb = &sb_p[c_idx[k]];
        ray_nurbs_newton(nuc, nvc, pu, pv, cp, kup, kvp, org, dir, d_hat, d_len,
                         P1, P2, tmin, sb->u_mid, sb->v_mid, j->max_iters,
                         j->tol, pid, best, best_t, fl);
    }
}

static void ray_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    ray_job_s *j = (ray_job_s *)vctx;
    const uint32_t total = j->hi - j->lo;
    const uint32_t a = j->lo + (uint32_t)((uint64_t)total * idx / chunks);
    const uint32_t b = j->lo + (uint32_t)((uint64_t)total * (idx + 1u) / chunks);
    uint32_t fl = 0u;
    uint32_t hits = 0u;

    for (uint32_t r = a; r < b; r++) {
        const bm_cad_ray ray = j->rays[r];
        const cv3 org = v3_make(ray.org[0], ray.org[1], ray.org[2]);
        const cv3 dir = v3_make(ray.dir[0], ray.dir[1], ray.dir[2]);
        if (!v3_isfinite(org) || !v3_isfinite(dir) || !isfinite(ray.tmin) ||
            !isfinite(ray.tmax)) {
            fl |= CAD_ST_NONFIN;
            continue;
        }
        float d_len = 0.0f;
        const cv3 d_hat = v3_normalize_safe(dir, &d_len);
        if (!isfinite(d_len)) {
            fl |= CAD_ST_NONFIN;
            continue;
        }
        if (d_len <= 0.0f || ray.tmin < 0.0f || ray.tmax < ray.tmin) {
            fl |= CAD_ST_RANGE;
            continue;
        }

        // Build exact orthonormal plane normals {P1, P2} perpendicular to d_hat.
        const float ax = fabsf(d_hat.x), ay = fabsf(d_hat.y), az = fabsf(d_hat.z);
        cv3 ref_e = (ax <= ay && ax <= az) ? v3_make(1.0f, 0.0f, 0.0f)
                    : (ay <= az)           ? v3_make(0.0f, 1.0f, 0.0f)
                                           : v3_make(0.0f, 0.0f, 1.0f);
        const cv3 P1 = v3_normalize_safe(v3_cross(d_hat, ref_e), NULL);
        const cv3 P2 = v3_cross(d_hat, P1);

        bm_cad_ray_hit best;
        memset(&best, 0, sizeof best);
        best.t = -1.0f;
        best.patch = BM_CAD_INVALID;
        float best_t = ray.tmax;

        // Traverse compact BVH2 over patch convex-hull AABBs.
        uint32_t stack[64];
        uint32_t sp = 0u;
        stack[sp++] = 0u;
        while (sp > 0u) {
            const cad_bvh_node_s *nd = &j->nodes[stack[--sp]];
            float tl = 0.0f, tr = 0.0f;
            const int hl =
                ray_box_hit_safe(org, dir, ray.tmin, best_t, nd->lmin, nd->lmax, &tl);
            const int hr =
                (nd->right != BM_CAD_INVALID) &&
                ray_box_hit_safe(org, dir, ray.tmin, best_t, nd->rmin, nd->rmax, &tr);
            if (hl && hr) {
                // Visit closer child first!
                if (tl <= tr) {
                    if (nd->rcount > 0u) {
                        if (nd->lcount > 0u) {
                            ray_test_patch(j, nd->left, org, dir, d_hat, d_len,
                                           P1, P2, ray.tmin, &best, &best_t, &fl);
                            if (tr <= best_t) {
                                ray_test_patch(j, nd->right, org, dir, d_hat,
                                               d_len, P1, P2, ray.tmin, &best,
                                               &best_t, &fl);
                            }
                        } else {
                            // Push far leaf? Test right after left subtree via stack:
                            if (sp < 64u) stack[sp++] = nd->left;
                            ray_test_patch(j, nd->right, org, dir, d_hat, d_len,
                                           P1, P2, ray.tmin, &best, &best_t, &fl);
                        }
                    } else if (nd->lcount > 0u) {
                        ray_test_patch(j, nd->left, org, dir, d_hat, d_len, P1,
                                       P2, ray.tmin, &best, &best_t, &fl);
                        if (tr <= best_t && sp < 64u) stack[sp++] = nd->right;
                    } else {
                        if (sp + 2u <= 64u) {
                            stack[sp++] = nd->right;
                            stack[sp++] = nd->left;
                        }
                    }
                } else {
                    if (nd->lcount > 0u) {
                        if (nd->rcount > 0u) {
                            ray_test_patch(j, nd->right, org, dir, d_hat, d_len,
                                           P1, P2, ray.tmin, &best, &best_t, &fl);
                            if (tl <= best_t) {
                                ray_test_patch(j, nd->left, org, dir, d_hat,
                                               d_len, P1, P2, ray.tmin, &best,
                                               &best_t, &fl);
                            }
                        } else {
                            if (sp < 64u) stack[sp++] = nd->right;
                            ray_test_patch(j, nd->left, org, dir, d_hat, d_len,
                                           P1, P2, ray.tmin, &best, &best_t, &fl);
                        }
                    } else if (nd->rcount > 0u) {
                        ray_test_patch(j, nd->right, org, dir, d_hat, d_len, P1,
                                       P2, ray.tmin, &best, &best_t, &fl);
                        if (tl <= best_t && sp < 64u) stack[sp++] = nd->left;
                    } else {
                        if (sp + 2u <= 64u) {
                            stack[sp++] = nd->left;
                            stack[sp++] = nd->right;
                        }
                    }
                }
            } else if (hl) {
                if (nd->lcount > 0u) {
                    ray_test_patch(j, nd->left, org, dir, d_hat, d_len, P1, P2,
                                   ray.tmin, &best, &best_t, &fl);
                } else if (sp < 64u) {
                    stack[sp++] = nd->left;
                }
            } else if (hr) {
                if (nd->rcount > 0u) {
                    ray_test_patch(j, nd->right, org, dir, d_hat, d_len, P1, P2,
                                   ray.tmin, &best, &best_t, &fl);
                } else if (sp < 64u) {
                    stack[sp++] = nd->right;
                }
            }
        }
        j->hits_out[r] = best;
        if (best.patch != BM_CAD_INVALID) hits++;
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
    if (hits > 0u) {
        atomic_fetch_add_explicit(&j->hit_cnt, hits, memory_order_relaxed);
    }
}

HIDDEN bm_status bm_cad_cpu_ray_nurbs_range(
    const bm_cad_ray_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const bm_cad_ray *rays, uint32_t lo, uint32_t hi,
    bm_cad_ray_hit *hits_out, uint32_t threads, uint32_t *hits_cnt_out)
{
    if (hi <= lo) {
        if (hits_cnt_out != NULL) *hits_cnt_out = 0u;
        return BM_OK;
    }
    const uint32_t np = desc->n_patches;
    const uint32_t sg = desc->sub_grid == 0u ? 4u : desc->sub_grid;
    const uint32_t max_it = desc->max_iters == 0u ? 20u : desc->max_iters;
    const float tol = desc->tol == 0.0f ? 1.0e-5f : desc->tol;
    const uint32_t max_nodes = np > 1u ? (np - 1u) : 1u;

    cad_aabb_s *p_boxes = (cad_aabb_s *)malloc((size_t)np * sizeof(cad_aabb_s));
    cad_subbox_s *s_boxes =
        (cad_subbox_s *)malloc((size_t)np * sg * sg * sizeof(cad_subbox_s));
    cad_bvh_node_s *nodes =
        (cad_bvh_node_s *)malloc((size_t)max_nodes * sizeof(cad_bvh_node_s));
    uint32_t *order = (uint32_t *)malloc((size_t)np * sizeof(uint32_t));
    if (p_boxes == NULL || s_boxes == NULL || nodes == NULL || order == NULL) {
        free(p_boxes); free(s_boxes); free(nodes); free(order);
        return BM_ERR_MEMORY;
    }
    uint32_t pre_fl = 0u;
    precompute_ray_hierarchy(np, desc->nu_ctrl, desc->nv_ctrl, desc->deg_u,
                             desc->deg_v, desc->flags, ctrl, knots_u, knots_v,
                             sg, p_boxes, s_boxes, &pre_fl);
    bm_status st = flags_to_status(pre_fl);
    if (st != BM_OK) {
        free(p_boxes); free(s_boxes); free(nodes); free(order);
        return st;
    }
    for (uint32_t i = 0u; i < np; i++) order[i] = i;
    uint32_t n_nodes = 1u;
    build_patch_bvh_rec(order, p_boxes, 0u, np, nodes, &n_nodes, 0u);
    free(order);
    free(p_boxes);

    ray_job_s job = {desc,  ctrl,    knots_u, knots_v, rays,    nodes, s_boxes,
                     sg,    max_it,  tol,     hits_out, lo,     hi,    0u, 0u};
    const uint32_t cnt = hi - lo;
    uint32_t chunks = bm_linalg_chunks_for((size_t)cnt * 512u, threads);
    if (chunks > cnt) chunks = cnt;
    if (chunks == 0u) chunks = 1u;
    if (threads <= 1u || chunks <= 1u) ray_worker(&job, 0u, 1u);
    else bm_pool_run(ray_worker, &job, threads, chunks);

    free(nodes);
    free(s_boxes);
    if (hits_cnt_out != NULL) {
        *hits_cnt_out = atomic_load_explicit(&job.hit_cnt, memory_order_relaxed);
    }
    return flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
}

bm_status bm_cpu_cad_ray_nurbs_f32(const bm_cad_ray_desc *desc,
                                   const float *ctrl, const float *knots_u,
                                   const float *knots_v,
                                   const bm_cad_ray *rays,
                                   bm_cad_ray_hit *hits_out,
                                   const bm_cad_params *params,
                                   bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ctrl == NULL || knots_u == NULL || knots_v == NULL ||
        rays == NULL || hits_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_ray_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nr = desc->n_rays;
    const size_t nk_sets =
        (desc->flags & BM_CAD_FLAG_SHARED_KNOTS) != 0u ? 1u : desc->n_patches;
    const cad_host_range outs[1] = {{hits_out, nr * sizeof(bm_cad_ray_hit)}};
    const cad_host_range ins[4] = {
        {ctrl, (size_t)desc->n_patches * desc->nu_ctrl * desc->nv_ctrl * 16u},
        {knots_u, nk_sets * (desc->nu_ctrl + desc->deg_u + 1u) * 4u},
        {knots_v, nk_sets * (desc->nv_ctrl + desc->deg_v + 1u) * 4u},
        {rays, nr * sizeof(bm_cad_ray)}};
    if (check_host_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

    uint32_t fl = validate_ctrl(desc->n_patches * desc->nu_ctrl * desc->nv_ctrl, ctrl);
    const uint32_t nku = desc->nu_ctrl + desc->deg_u + 1u;
    const uint32_t nkv = desc->nv_ctrl + desc->deg_v + 1u;
    for (uint32_t p = 0u; p < (uint32_t)nk_sets; p++) {
        fl |= validate_knots(desc->nu_ctrl, desc->deg_u, knots_u + (size_t)p * nku);
        fl |= validate_knots(desc->nv_ctrl, desc->deg_v, knots_v + (size_t)p * nkv);
    }
    for (uint32_t r = 0u; r < desc->n_rays; r++) {
        const bm_cad_ray *rp = &rays[r];
        if (!isfinite(rp->org[0]) || !isfinite(rp->org[1]) ||
            !isfinite(rp->org[2]) || !isfinite(rp->dir[0]) ||
            !isfinite(rp->dir[1]) || !isfinite(rp->dir[2]) ||
            !isfinite(rp->tmin) || !isfinite(rp->tmax)) {
            fl |= CAD_ST_NONFIN;
        }
    }
    st = flags_to_status(fl);
    if (st != BM_OK) return st;

    const uint32_t nt = resolve_threads(params, (uint64_t)desc->n_rays * 256u);
    uint32_t hcnt = 0u;
    st = bm_cad_cpu_ray_nurbs_range(desc, ctrl, knots_u, knots_v, rays, 0u,
                                    desc->n_rays, hits_out, nt, &hcnt);
    if (st != BM_OK) return st;
    if (info != NULL) {
        info->cpu_items = desc->n_rays;
        info->hit_or_conv_count = hcnt;
        double pk = 0.0;
        for (uint32_t r = 0u; r < desc->n_rays; r++) {
            if (hits_out[r].patch != BM_CAD_INVALID) {
                const double a = fabs((double)hits_out[r].t);
                if (a > pk) pk = a;
            }
        }
        double rms = 0.0;
        if (pk > 0.0 && hcnt > 0u) {
            double ssq = 0.0;
            for (uint32_t r = 0u; r < desc->n_rays; r++) {
                if (hits_out[r].patch != BM_CAD_INVALID) {
                    const double q = (double)hits_out[r].t / pk;
                    ssq += q * q;
                }
            }
            rms = pk * sqrt(ssq / (double)hcnt);
        }
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Flat RPN CSG SDF Evaluation & 8x8x4 Block-Order Marching Cubes
// ---------------------------------------------------------------------------

static inline float csg_smin(float a, float b, float k)
{
    const float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

static inline float eval_csg_sdf(uint32_t n_ops, const bm_cad_csg_op *ops,
                                 cv3 p_world)
{
    float vstack[BM_CAD_MAX_CSG_STACK];
    cv3 pstack[BM_CAD_MAX_CSG_XFORM];
    float sstack[BM_CAD_MAX_CSG_XFORM];
    int sp = 0;
    int xp = 0;
    cv3 p = p_world;

    for (uint32_t i = 0u; i < n_ops; i++) {
        const bm_cad_csg_op *op = &ops[i];
        const float *a = op->params;
        switch ((bm_cad_csg_opcode)op->opcode) {
        case BM_CAD_CSG_SPHERE: {
            const cv3 q = v3_make(p.x - a[4], p.y - a[5], p.z - a[6]);
            vstack[sp++] = norm3_safe(q) - a[0];
            break;
        }
        case BM_CAD_CSG_BOX: {
            const float dx = fabsf(p.x - a[4]) - a[0];
            const float dy = fabsf(p.y - a[5]) - a[1];
            const float dz = fabsf(p.z - a[6]) - a[2];
            const cv3 pos_d =
                v3_make(fmaxf(dx, 0.0f), fmaxf(dy, 0.0f), fmaxf(dz, 0.0f));
            vstack[sp++] =
                norm3_safe(pos_d) + fminf(fmaxf(dx, fmaxf(dy, dz)), 0.0f);
            break;
        }
        case BM_CAD_CSG_ROUNDED_BOX: {
            const float dx = fabsf(p.x - a[4]) - a[0];
            const float dy = fabsf(p.y - a[5]) - a[1];
            const float dz = fabsf(p.z - a[6]) - a[2];
            const cv3 pos_d =
                v3_make(fmaxf(dx, 0.0f), fmaxf(dy, 0.0f), fmaxf(dz, 0.0f));
            vstack[sp++] = norm3_safe(pos_d) +
                           fminf(fmaxf(dx, fmaxf(dy, dz)), 0.0f) - a[3];
            break;
        }
        case BM_CAD_CSG_CYLINDER: {
            const cv3 q = v3_make(p.x - a[4], p.y - a[5], p.z - a[6]);
            const float dx = norm2_safe(q.x, q.y) - a[0];
            const float dy = fabsf(q.z) - a[1];
            vstack[sp++] =
                norm2_safe(fmaxf(dx, 0.0f), fmaxf(dy, 0.0f)) +
                fminf(fmaxf(dx, dy), 0.0f);
            break;
        }
        case BM_CAD_CSG_CONE: {
            const cv3 q = v3_make(p.x - a[4], p.y - a[5], p.z - a[6]);
            const float r = a[0];
            const float hh = 0.5f * a[1];
            const float qx = norm2_safe(q.x, q.y);
            const float qy = q.z;
            const float ca_x = qx - fminf(qx, qy < 0.0f ? r : 0.0f);
            const float ca_y = fabsf(qy) - hh;
            const float k2x = -r;
            const float k2y = 2.0f * hh;
            const float klen = norm2_safe(k2x, k2y);
            const float ux = k2x / klen, uy = k2y / klen;
            const float tb = clampf_cad(
                fmaf(hh - qy, uy, (-qx) * ux) / klen, 0.0f, 1.0f);
            const float cb_x = fmaf(k2x, tb, qx);
            const float cb_y = fmaf(k2y, tb, qy - hh);
            const float sgn = (cb_x < 0.0f && ca_y < 0.0f) ? -1.0f : 1.0f;
            const float d_ca = norm2_safe(ca_x, ca_y);
            const float d_cb = norm2_safe(cb_x, cb_y);
            vstack[sp++] = sgn * fminf(d_ca, d_cb);
            break;
        }
        case BM_CAD_CSG_TORUS: {
            const cv3 q = v3_make(p.x - a[4], p.y - a[5], p.z - a[6]);
            const float qx = norm2_safe(q.x, q.y) - a[0];
            vstack[sp++] = norm2_safe(qx, q.z) - a[1];
            break;
        }
        case BM_CAD_CSG_CAPSULE: {
            const cv3 q = v3_make(p.x - a[4], p.y - a[5], p.z - a[6]);
            const float qz = q.z - clampf_cad(q.z, -a[1], a[1]);
            vstack[sp++] = norm3_safe(v3_make(q.x, q.y, qz)) - a[0];
            break;
        }
        case BM_CAD_CSG_PLANE: {
            const cv3 nhat =
                v3_normalize_safe(v3_make(a[0], a[1], a[2]), NULL);
            vstack[sp++] = v3_dot(nhat, p) + a[3];
            break;
        }
        case BM_CAD_CSG_UNION: {
            const float b = vstack[--sp];
            vstack[sp - 1] = fminf(vstack[sp - 1], b);
            break;
        }
        case BM_CAD_CSG_INTERSECT: {
            const float b = vstack[--sp];
            vstack[sp - 1] = fmaxf(vstack[sp - 1], b);
            break;
        }
        case BM_CAD_CSG_DIFF: {
            const float b = vstack[--sp];
            vstack[sp - 1] = fmaxf(vstack[sp - 1], -b);
            break;
        }
        case BM_CAD_CSG_SMOOTH_UNION: {
            const float b = vstack[--sp];
            vstack[sp - 1] = csg_smin(vstack[sp - 1], b, a[0]);
            break;
        }
        case BM_CAD_CSG_SMOOTH_INTER: {
            const float b = vstack[--sp];
            vstack[sp - 1] = -csg_smin(-vstack[sp - 1], -b, a[0]);
            break;
        }
        case BM_CAD_CSG_SMOOTH_DIFF: {
            const float b = vstack[--sp];
            vstack[sp - 1] = -csg_smin(-vstack[sp - 1], b, a[0]);
            break;
        }
        case BM_CAD_CSG_PUSH_XFORM: {
            pstack[xp] = p;
            sstack[xp] = a[12] > 0.0f ? a[12] : 1.0f;
            xp++;
            const float nx =
                fmaf(a[0], p.x, fmaf(a[1], p.y, fmaf(a[2], p.z, a[3])));
            const float ny =
                fmaf(a[4], p.x, fmaf(a[5], p.y, fmaf(a[6], p.z, a[7])));
            const float nz =
                fmaf(a[8], p.x, fmaf(a[9], p.y, fmaf(a[10], p.z, a[11])));
            p = v3_make(nx, ny, nz);
            break;
        }
        case BM_CAD_CSG_POP_XFORM: {
            xp--;
            p = pstack[xp];
            vstack[sp - 1] *= sstack[xp];
            break;
        }
        }
    }
    return vstack[0];
}

typedef struct csg_mc_job_s {
    const bm_cad_csg_desc *desc;
    const bm_cad_csg_op *ops;
    float *sdf;
    uint32_t *cell_meta;
    uint32_t *blk_v;
    uint32_t *blk_t;
    const uint32_t *blk_v_off;
    const uint32_t *blk_t_off;
    float *verts_out;
    float *normals_out;
    uint32_t *indices_out;
    uint32_t nbx, nby, nbz;
    _Atomic uint32_t flags;
} csg_mc_job_s;

static void csg_sdf_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    csg_mc_job_s *j = (csg_mc_job_s *)vctx;
    const uint32_t nx = j->desc->nx, ny = j->desc->ny, nz = j->desc->nz;
    const uint32_t z0 = (uint32_t)((uint64_t)nz * idx / chunks);
    const uint32_t z1 = (uint32_t)((uint64_t)nz * (idx + 1u) / chunks);
    const float ox = j->desc->origin[0], oy = j->desc->origin[1],
                oz = j->desc->origin[2];
    const float hx = j->desc->spacing[0], hy = j->desc->spacing[1],
                hz = j->desc->spacing[2];
    uint32_t fl = 0u;

    for (uint32_t iz = z0; iz < z1; iz++) {
        const float pz = fmaf((float)iz, hz, oz);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            const float py = fmaf((float)iy, hy, oy);
            float *row = j->sdf + ((size_t)iz * ny + iy) * nx;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                const float px = fmaf((float)ix, hx, ox);
                const float v =
                    eval_csg_sdf(j->desc->n_ops, j->ops, v3_make(px, py, pz));
                if (!isfinite(v)) fl |= CAD_ST_NONFIN;
                row[ix] = v;
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

static void mc_count_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    csg_mc_job_s *j = (csg_mc_job_s *)vctx;
    const uint32_t nx = j->desc->nx, ny = j->desc->ny, nz = j->desc->nz;
    const uint32_t nbx = j->nbx, nby = j->nby, nbz = j->nbz;
    const uint32_t n_blk = nbx * nby * nbz;
    const uint32_t b0 = (uint32_t)((uint64_t)n_blk * idx / chunks);
    const uint32_t b1 = (uint32_t)((uint64_t)n_blk * (idx + 1u) / chunks);
    const float iso = j->desc->iso_level;
    const size_t plane = (size_t)nx * ny;

    for (uint32_t blk = b0; blk < b1; blk++) {
        const uint32_t bz = blk / (nbx * nby);
        const uint32_t rem = blk - bz * (nbx * nby);
        const uint32_t by = rem / nbx;
        const uint32_t bx = rem - by * nbx;
        const uint32_t gx0 = bx << 3;
        const uint32_t gy0 = by << 3;
        const uint32_t gz0 = bz << 2;

        uint32_t v_acc = 0u;
        uint32_t t_acc = 0u;
        for (uint32_t tid = 0u; tid < 256u; tid++) {
            const uint32_t lx = tid & 7u;
            const uint32_t ly = (tid >> 3) & 7u;
            const uint32_t lz = tid >> 6;
            const uint32_t gx = gx0 + lx;
            const uint32_t gy = gy0 + ly;
            const uint32_t gz = gz0 + lz;
            if (gx >= nx || gy >= ny || gz >= nz) continue;

            const size_t vidx = (size_t)gz * plane + (size_t)gy * nx + gx;
            const int in000 = j->sdf[vidx] < iso;
            uint32_t mask3 = 0u;
            if (gx + 1u < nx && ((j->sdf[vidx + 1u] < iso) != in000)) {
                mask3 |= 1u;
            }
            if (gy + 1u < ny && ((j->sdf[vidx + nx] < iso) != in000)) {
                mask3 |= 2u;
            }
            if (gz + 1u < nz && ((j->sdf[vidx + plane] < iso) != in000)) {
                mask3 |= 4u;
            }
            uint32_t case_id = 0u;
            if (gx + 1u < nx && gy + 1u < ny && gz + 1u < nz) {
                if (in000) case_id |= 1u;
                if (j->sdf[vidx + 1u] < iso) case_id |= 2u;
                if (j->sdf[vidx + nx] < iso) case_id |= 4u;
                if (j->sdf[vidx + nx + 1u] < iso) case_id |= 8u;
                if (j->sdf[vidx + plane] < iso) case_id |= 16u;
                if (j->sdf[vidx + plane + 1u] < iso) case_id |= 32u;
                if (j->sdf[vidx + plane + nx] < iso) case_id |= 64u;
                if (j->sdf[vidx + plane + nx + 1u] < iso) case_id |= 128u;
            }
            const uint32_t nv = (mask3 & 1u) + ((mask3 >> 1) & 1u) + (mask3 >> 2);
            const uint32_t nt = k_mc_tri_count[case_id];
            j->cell_meta[vidx] =
                case_id | (mask3 << 8) | (v_acc << 11) | (t_acc << 21);
            v_acc += nv;
            t_acc += nt;
        }
        j->blk_v[blk] = v_acc;
        j->blk_t[blk] = t_acc;
    }
}

static inline cv3 mc_edge_point(uint32_t n_ops, const bm_cad_csg_op *ops,
                                cv3 p0, cv3 p1, float s0, float s1, float iso,
                                float h_min, int linear_only)
{
    float t0 = 0.0f, f0 = s0 - iso;
    float t1 = 1.0f, f1 = s1 - iso;
    const float df0 = f1 - f0;
    float t = (df0 != 0.0f) ? clampf_cad(-f0 / df0, 0.0f, 1.0f) : 0.5f;
    if (!linear_only) {
        int stag = 0;
        for (int it = 0; it < 10; it++) {
            const cv3 pm = v3_make(fmaf(t, p1.x - p0.x, p0.x),
                                   fmaf(t, p1.y - p0.y, p0.y),
                                   fmaf(t, p1.z - p0.z, p0.z));
            const float fm = eval_csg_sdf(n_ops, ops, pm) - iso;
            if (fabsf(fm) <= 1.0e-4f * h_min) break;
            const int side = ((fm < 0.0f) == (f0 < 0.0f)) ? -1 : 1;
            if (side == -1) { t0 = t; f0 = fm; }
            else { t1 = t; f1 = fm; }
            if (side == stag) {
                t = 0.5f * (t0 + t1);
                stag = 0;
            } else {
                const float df = f1 - f0;
                t = (df != 0.0f) ? clampf_cad(t0 - f0 * (t1 - t0) / df, t0, t1)
                                 : 0.5f * (t0 + t1);
                stag = side;
            }
        }
    }
    return v3_make(fmaf(t, p1.x - p0.x, p0.x), fmaf(t, p1.y - p0.y, p0.y),
                   fmaf(t, p1.z - p0.z, p0.z));
}

static inline cv3 mc_sdf_normal(uint32_t n_ops, const bm_cad_csg_op *ops, cv3 p,
                                float h_min)
{
    const float eps =
        fmaxf(1.0e-3f * h_min, 1.0e-5f * fmaxf(1.0f, v3_maxabs(p)));
    const float gx =
        eval_csg_sdf(n_ops, ops, v3_make(p.x + eps, p.y, p.z)) -
        eval_csg_sdf(n_ops, ops, v3_make(p.x - eps, p.y, p.z));
    const float gy =
        eval_csg_sdf(n_ops, ops, v3_make(p.x, p.y + eps, p.z)) -
        eval_csg_sdf(n_ops, ops, v3_make(p.x, p.y - eps, p.z));
    const float gz =
        eval_csg_sdf(n_ops, ops, v3_make(p.x, p.y, p.z + eps)) -
        eval_csg_sdf(n_ops, ops, v3_make(p.x, p.y, p.z - eps));
    return v3_normalize_safe(v3_make(gx, gy, gz), NULL);
}

static inline uint32_t mc_lookup_vid(const csg_mc_job_s *j, uint32_t gx,
                                     uint32_t gy, uint32_t gz, uint32_t axis)
{
    const size_t plane = (size_t)j->desc->nx * j->desc->ny;
    const size_t vidx = (size_t)gz * plane + (size_t)gy * j->desc->nx + gx;
    const uint32_t meta = j->cell_meta[vidx];
    const uint32_t mask3 = (meta >> 8) & 7u;
    const uint32_t lv = (meta >> 11) & 1023u;
    const uint32_t bx = gx >> 3;
    const uint32_t by = gy >> 3;
    const uint32_t bz = gz >> 2;
    const uint32_t blk = (bz * j->nby + by) * j->nbx + bx;
    const uint32_t sub =
        axis == 0u ? 0u : (axis == 1u ? (mask3 & 1u)
                                      : ((mask3 & 1u) + ((mask3 >> 1) & 1u)));
    return j->blk_v_off[blk] + lv + sub;
}

static void mc_emit_worker(void *vctx, uint32_t idx, uint32_t chunks)
{
    static const uint8_t k_owner[12][4] = {
        {0, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 1, 1, 0},
        {0, 0, 0, 1}, {1, 0, 0, 1}, {0, 0, 1, 1}, {1, 0, 1, 1},
        {0, 0, 0, 2}, {1, 0, 0, 2}, {0, 1, 0, 2}, {1, 1, 0, 2}};

    csg_mc_job_s *j = (csg_mc_job_s *)vctx;
    const uint32_t nx = j->desc->nx, ny = j->desc->ny, nz = j->desc->nz;
    const uint32_t nbx = j->nbx, nby = j->nby, nbz = j->nbz;
    const uint32_t n_blk = nbx * nby * nbz;
    const uint32_t b0 = (uint32_t)((uint64_t)n_blk * idx / chunks);
    const uint32_t b1 = (uint32_t)((uint64_t)n_blk * (idx + 1u) / chunks);
    const float ox = j->desc->origin[0], oy = j->desc->origin[1],
                oz = j->desc->origin[2];
    const float hx = j->desc->spacing[0], hy = j->desc->spacing[1],
                hz = j->desc->spacing[2];
    const float h_min = fminf(hx, fminf(hy, hz));
    const float iso = j->desc->iso_level;
    const int lin_only = (j->desc->flags & BM_CAD_CSG_FLAG_LINEAR_ONLY) != 0u;
    const size_t plane = (size_t)nx * ny;
    uint32_t fl = 0u;

    for (uint32_t blk = b0; blk < b1; blk++) {
        if (j->blk_v[blk] == 0u && j->blk_t[blk] == 0u) continue;
        const uint32_t bz = blk / (nbx * nby);
        const uint32_t rem = blk - bz * (nbx * nby);
        const uint32_t by = rem / nbx;
        const uint32_t bx = rem - by * nbx;
        const uint32_t gx0 = bx << 3;
        const uint32_t gy0 = by << 3;
        const uint32_t gz0 = bz << 2;
        const uint32_t bv_base = j->blk_v_off[blk];
        const uint32_t bt_base = j->blk_t_off[blk];

        for (uint32_t tid = 0u; tid < 256u; tid++) {
            const uint32_t gx = gx0 + (tid & 7u);
            const uint32_t gy = gy0 + ((tid >> 3) & 7u);
            const uint32_t gz = gz0 + (tid >> 6);
            if (gx >= nx || gy >= ny || gz >= nz) continue;

            const size_t vidx = (size_t)gz * plane + (size_t)gy * nx + gx;
            const uint32_t meta = j->cell_meta[vidx];
            const uint32_t case_id = meta & 255u;
            const uint32_t mask3 = (meta >> 8) & 7u;
            if (mask3 != 0u) {
                const uint32_t lv = (meta >> 11) & 1023u;
                uint32_t vid = bv_base + lv;
                const cv3 p0 = v3_make(fmaf((float)gx, hx, ox),
                                       fmaf((float)gy, hy, oy),
                                       fmaf((float)gz, hz, oz));
                const float s0 = j->sdf[vidx];
                for (uint32_t ax = 0u; ax < 3u; ax++) {
                    if ((mask3 & (1u << ax)) == 0u) continue;
                    const cv3 p1 =
                        ax == 0u ? v3_make(p0.x + hx, p0.y, p0.z)
                        : ax == 1u ? v3_make(p0.x, p0.y + hy, p0.z)
                                   : v3_make(p0.x, p0.y, p0.z + hz);
                    const float s1 =
                        ax == 0u ? j->sdf[vidx + 1u]
                        : ax == 1u ? j->sdf[vidx + nx]
                                   : j->sdf[vidx + plane];
                    const cv3 vp = mc_edge_point(j->desc->n_ops, j->ops, p0, p1,
                                                 s0, s1, iso, h_min, lin_only);
                    const cv3 vn =
                        mc_sdf_normal(j->desc->n_ops, j->ops, vp, h_min);
                    if (!v3_isfinite(vp) || !v3_isfinite(vn)) fl |= CAD_ST_NONFIN;
                    float *vo = j->verts_out + (size_t)vid * 4u;
                    float *no = j->normals_out + (size_t)vid * 4u;
                    vo[0] = vp.x; vo[1] = vp.y; vo[2] = vp.z; vo[3] = 0.0f;
                    no[0] = vn.x; no[1] = vn.y; no[2] = vn.z; no[3] = 0.0f;
                    vid++;
                }
            }
            const uint32_t nt = k_mc_tri_count[case_id];
            if (nt > 0u) {
                const uint32_t lt = meta >> 21;
                uint32_t *dst = j->indices_out + (size_t)(bt_base + lt) * 3u;
                const uint8_t *row = k_mc_tri_table[case_id];
                for (uint32_t t = 0u; t < nt; t++) {
                    for (uint32_t c = 0u; c < 3u; c++) {
                        const uint8_t e = row[t * 3u + c];
                        dst[t * 3u + c] = mc_lookup_vid(
                            j, gx + k_owner[e][0], gy + k_owner[e][1],
                            gz + k_owner[e][2], k_owner[e][3]);
                    }
                }
            }
        }
    }
    if (fl != 0u) atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

bm_status bm_cpu_cad_csg_sdf_mc_f32(const bm_cad_csg_desc *desc,
                                    const bm_cad_csg_op *ops, float *sdf_out,
                                    float *verts_out, float *normals_out,
                                    uint32_t *indices_out,
                                    uint32_t *counts_out,
                                    const bm_cad_params *params,
                                    bm_cad_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || ops == NULL || verts_out == NULL ||
        normals_out == NULL || indices_out == NULL || counts_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_cad_params_check(params);
    if (st != BM_OK) return st;
    st = bm_cad_csg_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t n_vox =
        (size_t)desc->nx * (size_t)desc->ny * (size_t)desc->nz;
    const cad_host_range outs[5] = {
        {sdf_out, sdf_out ? n_vox * 4u : 0u},
        {verts_out, (size_t)desc->max_verts * 16u},
        {normals_out, (size_t)desc->max_verts * 16u},
        {indices_out, (size_t)desc->max_tris * 12u},
        {counts_out, 8u}};
    const cad_host_range ins[1] = {
        {ops, (size_t)desc->n_ops * sizeof(bm_cad_csg_op)}};
    if (check_host_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    st = bm_cad_csg_ops_check(desc->n_ops, ops);
    if (st != BM_OK) return st;

    const uint32_t nbx = (desc->nx + 7u) >> 3;
    const uint32_t nby = (desc->ny + 7u) >> 3;
    const uint32_t nbz = (desc->nz + 3u) >> 2;
    const uint32_t n_blk = nbx * nby * nbz;

    float *sdf_owned = NULL;
    float *sdf = sdf_out;
    if (sdf == NULL) {
        sdf_owned = (float *)malloc(n_vox * sizeof(float));
        if (sdf_owned == NULL) return BM_ERR_MEMORY;
        sdf = sdf_owned;
    }
    uint32_t *cell_meta = (uint32_t *)calloc(n_vox, sizeof(uint32_t));
    uint32_t *blk_buf = (uint32_t *)malloc((size_t)n_blk * 4u * sizeof(uint32_t));
    if (cell_meta == NULL || blk_buf == NULL) {
        free(sdf_owned); free(cell_meta); free(blk_buf);
        return BM_ERR_MEMORY;
    }
    uint32_t *blk_v = blk_buf;
    uint32_t *blk_t = blk_buf + n_blk;
    uint32_t *blk_v_off = blk_buf + (size_t)n_blk * 2u;
    uint32_t *blk_t_off = blk_buf + (size_t)n_blk * 3u;

    const uint32_t nt = resolve_threads(params, (uint64_t)n_vox * desc->n_ops);
    csg_mc_job_s job = {desc,      ops,      sdf,       cell_meta, blk_v,
                        blk_t,     blk_v_off, blk_t_off, verts_out, normals_out,
                        indices_out, nbx,    nby,       nbz,       0u};

    uint32_t z_chunks = desc->nz < (uint32_t)BM_POOL_MAX_CHUNKS
                            ? desc->nz
                            : (uint32_t)BM_POOL_MAX_CHUNKS;
    if (nt <= 1u || z_chunks <= 1u) csg_sdf_worker(&job, 0u, 1u);
    else bm_pool_run(csg_sdf_worker, &job, nt, z_chunks);
    st = flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));
    if (st != BM_OK) {
        free(sdf_owned); free(cell_meta); free(blk_buf);
        return st;
    }

    uint32_t b_chunks = n_blk < (uint32_t)BM_POOL_MAX_CHUNKS
                            ? n_blk
                            : (uint32_t)BM_POOL_MAX_CHUNKS;
    if (nt <= 1u || b_chunks <= 1u) mc_count_worker(&job, 0u, 1u);
    else bm_pool_run(mc_count_worker, &job, nt, b_chunks);

    uint64_t tot_v = 0ull, tot_t = 0ull;
    for (uint32_t b = 0u; b < n_blk; b++) {
        blk_v_off[b] = (uint32_t)tot_v;
        blk_t_off[b] = (uint32_t)tot_t;
        tot_v += blk_v[b];
        tot_t += blk_t[b];
    }
    counts_out[0] = (tot_v <= UINT32_MAX) ? (uint32_t)tot_v : UINT32_MAX;
    counts_out[1] = (tot_t <= UINT32_MAX) ? (uint32_t)tot_t : UINT32_MAX;
    if (tot_v > (uint64_t)desc->max_verts || tot_t > (uint64_t)desc->max_tris) {
        free(sdf_owned); free(cell_meta); free(blk_buf);
        return BM_ERR_RANGE;
    }

    if (tot_v > 0ull || tot_t > 0ull) {
        if (nt <= 1u || b_chunks <= 1u) mc_emit_worker(&job, 0u, 1u);
        else bm_pool_run(mc_emit_worker, &job, nt, b_chunks);
    }
    st = flags_to_status(atomic_load_explicit(&job.flags, memory_order_relaxed));

    free(sdf_owned);
    free(cell_meta);
    free(blk_buf);
    if (st != BM_OK) return st;

    if (info != NULL) {
        info->cpu_items = n_vox;
        info->total_verts = (uint32_t)tot_v;
        info->total_tris = (uint32_t)tot_t;
        if (tot_v > 0ull) {
            host_vec4_stats(verts_out, (uint32_t)tot_v, &info->output_rms,
                            &info->output_peak);
        }
    }
    return BM_OK;
}
