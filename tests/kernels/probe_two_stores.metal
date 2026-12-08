// SPDX-License-Identifier: Apache-2.0
// Two stores with a chain of float operations between them. The run path reads
// back buffer 0 only, so the second output starts 4096 elements into it, past
// every element the first one writes for up to 4096 threads.
//
// The run path fills buffer 0 with zeros, and neither store can write zero:
// the first writes 1, and with a = 2 the chain runs 3, 5, -3, -1, 3, 4, 2, so
// it ends at 2. Skipping one of the last six operations ends it at -2, -14, 6,
// -6, 1 or 4. Skipping the fma leaves v at its register's old value r and ends
// the chain at 2r - 4; on this GPU r is 1 and the chain ends at -2. A zero left
// in either output therefore means its store did not run.
//
// out may alias x, so the first store stays ahead of the load. The chain starts
// from x, so it cannot move into the constant program.
#include <metal_stdlib>
using namespace metal;

kernel void base(device float *out [[buffer(0)]],
                 const device float *x [[buffer(1)]],
                 const device float *y [[buffer(2)]],
                 constant float &a [[buffer(3)]],
                 uint i [[thread_position_in_grid]])
{
    device float *out2 = out + 4096;
    out[i] = 1.0f;
    float v = fma(x[i], 0.0f, 3.0f);
    v = v + a;
    v = a - v;
    v = v + a;
    v = a - v;
    v = fma(v, a, -a);
    v = v - a;
    out2[i] = v;
}
