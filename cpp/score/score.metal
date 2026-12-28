// Compute colour differences and texture gaps on Metal.
#include <metal_stdlib>
using namespace metal;
#define SCORE_READ device const
#define SCORE_CONST constant
#include "score_pixels.inc"

kernel void score_pixels(device const uchar *photo [[buffer(0)]], device const uchar *render [[buffer(1)]],
                         device const uchar *near_mask [[buffer(2)]], device uint *output [[buffer(3)]],
                         constant int *params [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    output[index] = score_pixel(photo, render, near_mask, params[0], params[1], params + 2, index);
}
