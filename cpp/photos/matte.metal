// Evaluate the same multiscale colour estimate for every full-resolution photo pixel.
#include <metal_stdlib>
using namespace metal;
#define MAT_IN device const
#define MAT_OUT device
#include "interpolate.inc"

kernel void estimate(device const float4 *levels [[buffer(0)]], device const Tap *coords [[buffer(1)]],
                     device float *out [[buffer(2)]], constant Pyramid &p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    neighbourhood(levels, coords, out, p, i);
}

// Reflect across the edge sample without repeating it, including tiny images.
inline int reflected(int x, int extent) {
    if (extent <= 1)
        return 0;
    int period = 2 * (extent - 1);
    int at = abs(x) % period;
    return at < extent ? at : period - at;
}

// Large OpenCV float row filters accumulate from left to right, while
// columns pair symmetric samples from the centre out. Rounding at those
// same points matters because the scalp solve thresholds the result.
kernel void weighted_blur(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(1)]],
                          constant float *weight [[buffer(2)]], constant int4 &shape [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    int w = shape.x, h = shape.y, r = shape.z, x = int(i) % w, y = int(i) / w;
    float4 sum = 0.f;
    if (!shape.w) {
        for (int k = -r; k <= r; k++)
            sum = fma(src[y * w + reflected(x + k, w)], float4(weight[k + r]), sum);
    } else {
        sum = src[i] * weight[r];
        for (int k = 1; k <= r; k++) {
            float4 pair = src[x + w * reflected(y + k, h)] + src[x + w * reflected(y - k, h)];
            sum = fma(pair, float4(weight[k + r]), sum);
        }
    }
    dst[i] = sum;
}
