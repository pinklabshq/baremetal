// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

struct bm_chase_args {
    uint start;
    uint iters;
};

kernel void bm_chase(device const uint *chain [[buffer(0)]],
                     constant bm_chase_args &args [[buffer(1)]],
                     device uint *out [[buffer(2)]])
{
    uint i = args.start;
    for (uint n = 0; n < args.iters; n++) {
        i = chain[i];
    }
    out[0] = i;
}
