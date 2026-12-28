#include "fringe.inc"
kernel void fb_fringe(device const packed_float3 *photo [[buffer(0)]],device const packed_float3 *soft [[buffer(1)]],
                      device const packed_float3 *bare [[buffer(2)]],device const float *raw [[buffer(3)]],device const float *top [[buffer(4)]],
                      device const float *bottom [[buffer(5)]],device float *restored [[buffer(6)]],device float *strands [[buffer(7)]],device float *paint [[buffer(8)]],
                      constant float *tone [[buffer(9)]],uint i [[thread_position_in_grid]]) {
    float3 value=float3(photo[i])-float3(soft[i]);
    float3 way=float3(tone[0],tone[1],tone[2])-float3(bare[i]);
    float3 x=value*way, y=way*way;
    float detail=detail_cover(raw[i], x.x+x.y+x.z,y.x+y.y+y.z);
    float hair=dense(detail,top[i],bottom[i]);
    restored[i]=detail;
    strands[i]=hair;
    paint[i]=remaining(detail,hair);
}
