// Expose the shared numerical kernels as Apple GPU entry points.
#include <metal_stdlib>
using namespace metal;
#define READ const device
#define WRITE device
#define FN inline
#define SQRT sqrt
#define ABS abs
#define EXP exp
#define FLOOR floor
#include "kernels.inc"
kernel void run(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                device const float *c [[buffer(2)]], device const float *d [[buffer(3)]],
                device float *out [[buffer(4)]], constant int *args [[buffer(5)]],
                uint i [[thread_position_in_grid]]) {
    element(int(i), args[0], args[1], args[2], args[3], args[4], args[5], a, b, c, d, out);
}

#define CEIL ceil
#define MINIMUM min
#define MAXIMUM max
#define NEAREST rint
#define STORE_NEAR(buf, i, v)                                                                                \
    atomic_fetch_max_explicit((device atomic_uint *)(buf + i), as_type<uint>(v), memory_order_relaxed)
using ShadowReal = float;
#include "shadows.inc"
kernel void lighting(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                     device const float *c [[buffer(2)]], device const float *d [[buffer(3)]],
                     device float *out [[buffer(4)]], constant int *args [[buffer(5)]],
                     device float *depth [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (args[0] == 9)
        cast_shadow(int(i), args[2], args[3], a, b, d, depth);
    else
        gather_light(int(i), args[3], args[5], args[4], c, d, depth, out);
}
