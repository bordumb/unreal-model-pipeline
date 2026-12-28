// Measure colour, exposure and pupil regions on Metal.
#include <metal_stdlib>
using namespace metal;

inline int mirror_edge(int k,int n) {
    if(k>=0&&k<n)return k;
    if(k>=1-n&&k<2*n-1)return k<0?-k:2*n-2-k;
    int x=abs(k)%(2*n-2);
    return x>=n?2*n-2-x:x;
}

// Same reflected Gaussian in both axes. RGB and known coverage share a pass.
kernel void fb_blur(device const float4 *src [[buffer(0)]],device float4 *dst [[buffer(1)]],
                    constant float *weight [[buffer(2)]],constant int4 &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    int stride=p.z,n=stride==1?p.x:p.y,r=p.w,x=(int(i)/stride)%n;
    float4 v=src[i]*weight[0];
    int base=int(i)-stride*x;
    for(int k=1;k<=r;k++){
        int l=mirror_edge(x-k,n),h=mirror_edge(x+k,n);
        v+=(src[base+stride*l]+src[base+stride*h])*weight[k];
    }
    dst[i]=v;
}

// The 401–1601-tap wall passes would reread the same row hundreds
// of times from device memory. Stage a block and both mirrored halos once.
// Transpose while storing so the next pass again reads contiguous rows.
kernel void fb_tiled(device const float4 *src [[buffer(0)]],device float4 *dst [[buffer(1)]],
                     constant float *weight [[buffer(2)]],constant int4 &p [[buffer(3)]],
                     uint lane [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
    threadgroup float4 line[256+2*800];
    int width=p.z<=1?p.x:p.y,height=p.z<=1?p.y:p.x;
    int tiles=(width+255)/256,r=p.w,row=int(group)/tiles,start=(int(group)%tiles)*256;
    for(int i=int(lane);i<256+2*r;i+=256)
        line[i]=src[row*width+mirror_edge(start+i-r,width)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int x=start+int(lane),mid=r+int(lane);
    if(x>=width)return;
    // The lamp mask is fed back after PNG quantization. Match the row
    // filter's left-to-right accumulation before the paired column pass.
    if(p.z==0) {
        float4 sum=0.f;
        for(int k=-r;k<=r;k++)sum=fma(line[mid+k],float4(weight[abs(k)]),sum);
        dst[x*height+row]=sum;
        return;
    }
    float4 v=line[mid]*weight[0];
    for(int k=1;k<=r;k++)v+=(line[mid-k]+line[mid+k])*weight[k];
    dst[x*height+row]=v;
}

kernel void fb_wall(device const float4 *src [[buffer(0)]],device float4 *dst [[buffer(1)]],
                    constant int &first [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    float4 previous=first?float4(0,0,0,1):dst[i];
    float4 blur=src[i];
    float take=previous.w*clamp(blur.w/.3f,0.f,1.f);
    previous.xyz+=take*blur.xyz/max(1.e-6f,blur.w);
    previous.w-=take;
    dst[i]=previous;
}

kernel void fb_ratio(device const float4 *photo [[buffer(0)]],device const float4 *render [[buffer(1)]],
                     device const uint *ids [[buffer(2)]], device float4 *out [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    out[i]=float4(photo[ids[i]].xyz/max(render[ids[i]].xyz,1.e-3f),0.f);
}
kernel void fb_spread(device const float4 *ratio [[buffer(0)]],device const float *median [[buffer(1)]],
                      device float4 *out [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    float3 center=float3(median[0]+median[1],median[2]+median[3],median[4]+median[5])*.5f;
    float3 deviation=abs(ratio[i].xyz/max(center,1.e-20f)-1.f);
    out[i]=float4((deviation.x+deviation.y+deviation.z)/3.f);
}

// Exact order statistics over non-negative floats. Independent workgroups
// select the two adjacent ranks of each channel without sorting the image.
kernel void fb_select(device const float4 *values [[buffer(0)]],device float *out [[buffer(1)]],
                      constant uint *params [[buffer(2)]],uint lane [[thread_index_in_threadgroup]],
                      uint k [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint count[256];
    threadgroup uint prefix,rank;
    if(lane==0){prefix=0;rank=params[1+k];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int bit=24;bit>=0;bit-=8){
        atomic_store_explicit(count+lane,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint key=prefix;
        uint mask=bit==24?0u:~((1u<<(bit+8))-1u);
        for(uint j=lane;j<params[0];j+=256){
            uint x=as_type<uint>(values[j][k/2]);
            if((x&mask)==key)atomic_fetch_add_explicit(count+((x>>bit)&255u),1u,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lane==0){
            for(uint i=0;i<256;i++){
                uint n=atomic_load_explicit(count+i,memory_order_relaxed);
                if(rank<n){prefix|=i<<bit;break;}
                rank-=n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane==0)out[k]=as_type<float>(prefix);
}

kernel void fb_pupil(device const float4 *grey [[buffer(0)]],device const int2 *xy [[buffer(1)]],
                     device float *out [[buffer(2)]],constant int2 &size [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    float row[23];
    for(int j=0;j<23;j++) {
        int2 pos=xy[i*23+j];
        int u=pos.x/32,v=pos.y/32;
        float x=(pos.x-u*32)/32.f,y=(pos.y-v*32)/32.f;
        int a=v*size.x+u;
        float value=0;
        if(pos.x>=0&&pos.y>=0&&u+1<size.x&&v+1<size.y)
            value=grey[a].x*((1.f-x)*(1.f-y))+grey[a+1].x*(x*(1.f-y))+
                  grey[a+size.x].x*((1.f-x)*y)+grey[a+size.x+1].x*(x*y);
        int k=j;
        while(k>0&&value<row[k-1]){row[k]=row[k-1];k--;}
        row[k]=value;
    }
    out[i]=row[11];
}

// Area-average a 2x2 sRGB block before decoding. The camera uses rounded
// bytes, and decoding individual subpixels first would brighten highlights.
kernel void fb_gloss(device const uchar *rgb [[buffer(0)]],
                     device const int *indices [[buffer(1)]],
                     device float *output [[buffer(2)]],
                     constant int2 &p [[buffer(3)]],
                     constant float *linear [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    int k=indices[i], stride=6*p.x;
    int index=p.y==1?3*k:2*stride*(k/p.x)+6*(k%p.x);
    float total=0;
    for(int c=0;c<3;++c){
        int at=index+c, channel=int(rgb[at]);
        if(p.y==2)
            channel=(channel+int(rgb[at+3])+int(rgb[at+stride])+int(rgb[at+stride+3])+2)>>2;
        total+=linear[channel];
    }
    output[i]=sqrt(clamp(total/3.f,0.f,1.f));
}
#ifdef LL_PHOTO_HAIRLINE
#include "../hair/feather.metal"
#include "../photos/fringe.metal"
#include "wisps.metal"
#endif

#if LL_PHOTO_HAIRLINE
#define LOWER_INPUT device const uchar *
#include "../photos/lower.inc"
#undef LOWER_INPUT
kernel void fb_backing(device const ushort2 *input [[buffer(0)]], device ushort2 *output [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    int share = lower_share(input[i].x, input[i].y);
    output[i] = ushort2(share, lower_guard(share, input[i].y));
}
kernel void fb_lower(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                     constant int *dims [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] = uchar(lower_pixel(src, int(i), dims[0], dims[1], dims[2]));
}
#endif
