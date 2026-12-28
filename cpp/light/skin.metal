// Execute coverage, filtering and texture composition passes on Metal.
#include <metal_stdlib>
using namespace metal;

// The RGB numerator and trust travel together through all blur levels.
// A shared scalar coverage plane keeps UV island boundaries independent.
struct Args {
    int size, scale, radius, axis;
    int view, first, last, reserved;
    float4 usual;
};
inline int reflect101(int x, int n) {
    if (x >= 0 && x < n)
        return x;
    if (n == 1)
        return 0;
    int p = abs(x) % (2 * (n - 1));
    return p < n ? p : 2 * (n - 1) - p;
}
template <class T>
kernel void reduce_area(device const T *src [[buffer(0)]], device T *dst [[buffer(1)]],
                        constant Args &a [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    int n = a.size / a.scale;
    int base = ((i / n) * a.size + i % n) * a.scale;
    T sum = 0.f;
    for (int y = 0; y < a.scale; y++)
        for (int x = 0; x < a.scale; x++)
            sum += src[base + y * a.size + x];
    dst[i] = sum;
}
template <class T>
kernel void convolve(device const T *src [[buffer(0)]], device T *dst [[buffer(1)]],
                     constant float *kernel_weights [[buffer(8)]], constant Args &a [[buffer(9)]],
                     uint i [[thread_position_in_grid]]) {
    int n = a.size / a.scale;
    int x = a.axis ? i / n : i % n, step = a.axis ? n : 1;
    T sum = 0.f;
    if (x >= a.radius && x + a.radius < n) {
        int start = int(i) - a.radius * step;
        for (int k = 0; k <= 2 * a.radius; k++)
            sum += src[start + k * step] * kernel_weights[k];
    } else {
        int base = int(i) - x * step;
        for (int k = -a.radius; k <= a.radius; k++)
            sum += src[base + reflect101(x + k, n) * step] * kernel_weights[k + a.radius];
    }
    dst[i] = sum;
}
template [[host_name("reduce1")]] kernel void reduce_area<float>(device const float *, device float *,
                                                                 constant Args &, uint);
template [[host_name("reduce4")]] kernel void reduce_area<float4>(device const float4 *, device float4 *,
                                                                  constant Args &, uint);
template [[host_name("blur1")]] kernel void convolve<float>(device const float *, device float *,
                                                            constant float *, constant Args &, uint);
template [[host_name("blur4")]] kernel void convolve<float4>(device const float4 *, device float4 *,
                                                             constant float *, constant Args &, uint);

template <class T> inline T lookup(device const T *src, constant Args &a, uint i) {
    if (a.scale == 1)
        return src[i];
    int n = a.size / a.scale;
    float x = clamp((float(i % a.size) + .5f) / a.scale - .5f, 0.f, float(n - 1));
    float y = clamp((float(i / a.size) + .5f) / a.scale - .5f, 0.f, float(n - 1));
    int u = int(x), v = int(y), l = v * n + u, r = l + int(u + 1 < n), d = v + 1 < n ? n : 0;
    x -= float(u);
    y -= float(v);
    return ((1.f - x) * src[l] + x * src[r]) * (1.f - y) + ((1.f - x) * src[l + d] + x * src[r + d]) * y;
}
inline float4 normalized(device const float4 *values, device const float *valid, constant Args &a, uint i) {
    return lookup(values, a, i) / max(lookup(valid, a, i), .001f * a.scale * a.scale);
}
kernel void owner(device float4 *trust [[buffer(0)]], device const float4 *scores [[buffer(1)]],
                  device uchar *winner [[buffer(2)]], device const float *valid [[buffer(3)]],
                  constant Args &a [[buffer(9)]],
                  uint i [[thread_position_in_grid]]) {
    float4 soft = lookup(scores, a, i);
    float3 score = select(float3(0.f), soft.xyz, trust[i].xyz > .03f);
    float support = soft.w / max(lookup(valid, a, i), .001f * a.scale * a.scale);
    trust[i].w = clamp((support - .45f) / .5f, 0.f, 1.f);
    winner[i] = score.x >= max(score.y, score.z) ? 0 : (score.y >= score.z ? 1 : 2);
}
kernel void extrapolate(device const float4 *values [[buffer(0)]], device const float *valid [[buffer(1)]],
                        device const float4 *known [[buffer(2)]], device float4 *dest [[buffer(3)]],
                        device const float *mask [[buffer(4)]], device const uchar *winner [[buffer(5)]],
                        constant Args &a [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (mask[i] == 0.f) {
        dest[i] = 0.f;
        return;
    }
    float4 base = a.first ? known[i] : dest[i];
    float4 soft = normalized(values, valid, a, i);
    float add = clamp(soft.w / .05f, 0.f, 1.f) * (1.f - base.w);
    base.xyz += soft.xyz * (add / max(soft.w, 1e-6f));
    base.w += add;
    if (a.last) {
        base.xyz += a.usual.xyz * (1.f - base.w);
        base.w = winner[i] == a.view ? 1.f : 0.f;
    }
    dest[i] = base;
}
kernel void pyramid(device const float4 *values [[buffer(0)]], device const float *valid [[buffer(1)]],
                    device float4 *current [[buffer(2)]], device float4 *mix_color [[buffer(3)]],
                    device float4 *broad [[buffer(4)]], device const float *mask [[buffer(5)]],
                    constant Args &a [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (mask[i] == 0.f)
        return;
    float4 base = current[i], next = normalized(values, valid, a, i);
    float4 fine = float4((base.xyz - next.xyz) * next.w, next.w);
    mix_color[i] = a.view == 0 ? fine : mix_color[i] + fine;
    if (a.last) {
        float4 most = float4(next.xyz * next.w, next.w);
        broad[i] = a.view == 0 ? most : broad[i] + most;
    }
    current[i] = float4(next.xyz, base.w);
}
kernel void combine(device const float4 *fine [[buffer(0)]], device const float4 *broad [[buffer(1)]],
                    device float4 *dest [[buffer(2)]], device const float4 *trust [[buffer(3)]],
                    device const float *mask [[buffer(4)]], constant Args &a [[buffer(9)]],
                    uint i [[thread_position_in_grid]]) {
    if (mask[i] == 0.f) {
        dest[i] = 0.f;
        return;
    }
    float3 rgb = a.first ? float3(0.f) : dest[i].xyz;
    rgb += fine[i].xyz / max(fine[i].w, 1e-6f);
    if (a.last) {
        rgb += broad[i].xyz / max(broad[i].w, 1e-6f);
        rgb = max(rgb, 0.f);
        rgb = rgb * rgb * rgb;
    }
    float3 weights = trust[i].xyz;
    dest[i] = float4(rgb, max(weights.x, max(weights.y, weights.z)));
}
kernel void gather_spread(device const float4 *values [[buffer(0)]], device const int *hits [[buffer(1)]],
                          device packed_float3 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = values[hits[i]].xyz;
}
kernel void weighted(device float4 *current [[buffer(0)]], device const float4 *trust [[buffer(1)]],
                     constant Args &a [[buffer(9)]],
                     uint i [[thread_position_in_grid]]) {
    float4 v = current[i];
    if (a.reserved)
        v.xyz = clamp(v.xyz, .002f, 1.f);
    v.w *= trust[i].w;
    current[i] = float4(v.xyz * v.w, v.w);
}
kernel void extend(device const float4 *src [[buffer(0)]], device const int *donor [[buffer(1)]],
                   device const int *hits [[buffer(2)]], device const float *cuts [[buffer(3)]],
                   device packed_uchar3 *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float3 rgb = src[hits[donor[i]]].xyz;
    uchar3 code;
    for (int c = 0; c < 3; c++) {
        int lo = 0, hi = 255;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (rgb[c] < cuts[mid])
                hi = mid;
            else
                lo = mid + 1;
        }
        code[c] = uchar(lo);
    }
    out[i] = code;
}

// The packed photo has two float4s per pixel. Sample both at the exact
// projected coordinate so that colour, depth and all masks remain aligned.
kernel void sample_photo(device const float4 *src [[buffer(0)]], device const float2 *xy [[buffer(1)]],
                         device float4 *dest [[buffer(2)]], constant Args &a [[buffer(9)]],
                         uint i [[thread_position_in_grid]]) {
    uint w = a.size, h = a.scale;
    float2 pos = clamp(xy[i], float2(0), float2(w - 1, h - 1));
    uint x = uint(pos.x), y = uint(pos.y);
    float u = pos.x - x, v = pos.y - y;
    uint left = 2 * (y * w + x), right = left + (x + 1 < w ? 2 : 0);
    uint down = y + 1 < h ? 2 * w : 0;
    for (uint k = 0; k != 2; ++k) {
        float4 top = src[left + k] * (1.f - u) + u * src[right + k];
        float4 bottom = src[left + down + k] * (1.f - u) + u * src[right + down + k];
        dest[2 * i + k] = (1.f - v) * top + v * bottom;
    }
}

kernel void gather_uv(device const packed_float3 *source [[buffer(0)]], device const int *donor [[buffer(1)]],
                      device const int *hits [[buffer(2)]], device float4 *dest [[buffer(3)]],
                      constant Args &a [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    int n = a.size / a.scale;
    int first = ((i / n) * a.size + i % n) * a.scale;
    float4 sum = 0.f;
    for (int y = 0; y < a.scale; ++y)
        for (int x = 0; x < a.scale; ++x) {
            int pixel = first + y * a.size + x;
            int id = donor[pixel];
            if (hits[id] == pixel)
                sum += float4(float3(source[id]), 1.f);
        }
    dest[i] = sum;
}

kernel void resolve_uv(device const float4 *filtered [[buffer(0)]], device const int *hits [[buffer(1)]],
                       device packed_float3 *dest [[buffer(2)]], constant Args &a [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    float4 weighted = lookup(filtered, a, hits[i]);
    dest[i] = weighted.xyz / max(weighted.w, .001f * a.scale * a.scale);
}
