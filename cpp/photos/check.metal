// Resample one input tensor on Metal.
#include <metal_stdlib>
using namespace metal;
#define PHOTO_SRC device const
#define PHOTO_DST device
#include "check_image.inc"
kernel void photo_tensor(device const uchar *image [[buffer(0)]], device float *out [[buffer(1)]],
                         device const int *params [[buffer(2)]], uint pos [[thread_position_in_grid]]) {
    photo_pixel(image, out, params, pos);
}
