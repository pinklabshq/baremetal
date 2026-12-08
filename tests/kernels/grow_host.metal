// SPDX-License-Identifier: Apache-2.0
kernel void grow(device const float *x [[buffer(0)]],
                 device float *out [[buffer(1)]],
                 uint i [[thread_position_in_grid]])
{
    float v = x[i];
    float r = 0.03125f;
    r = metal::fma(r, v, -0.0625f);
    r = metal::fma(r, v, 0.09375f);
    r = metal::fma(r, v, -0.125f);
    r = metal::fma(r, v, 0.15625f);
    r = metal::fma(r, v, -0.1875f);
    r = metal::fma(r, v, 0.21875f);
    r = metal::fma(r, v, -0.25f);
    r = metal::fma(r, v, 0.28125f);
    out[i] = r;
}
