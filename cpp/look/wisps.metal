#define WISP_DATA device
#include "wisps.inc"
#undef WISP_DATA

// At setup read opacity, person and brow protection. After a capture read only the colour residual.
kernel void fb_wisps(device const float2 *xy [[buffer(0)]],device const float *a [[buffer(1)]],
                     device const float *b [[buffer(2)]],device const float *c [[buffer(3)]],
                     device packed_float3 *out [[buffer(4)]],constant int3 &params [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    float2 p=clamp(xy[i],-1e6f,1e6f);
    int2 q=int2(floor(p));
    float2 d=p-float2(q);
    float3 rgb;
    if(params.z) {
        for(int k=0;k<3;k++)
            rgb[k]=wisp_linear(a+k,params.x,params.y,3,q.x,q.y,d.x,d.y);
    } else {
        rgb.x=wisp_cubic(a,params.x,params.y,q.x,q.y,d.x,d.y);
        rgb.y=wisp_linear(b,params.x,params.y,1,q.x,q.y,d.x,d.y);
        rgb.z=wisp_linear(c,params.x,params.y,1,q.x,q.y,d.x,d.y);
    }
    out[i]=packed_float3(rgb);
}
