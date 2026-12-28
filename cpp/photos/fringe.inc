// Same projection, clipping and two-layer opacity model on CPU and GPU.
inline float detail_cover(float raw, float projection, float contrast) {
    float change = projection / max(contrast,1e-4f);
    float strength = clamp(raw / .06f,0.f,1.f) * clamp((1.f - raw) / .04f,0.f,1.f);
    return clamp(raw + clamp(1.5f*change,-.18f,.18f)*strength,0.f,1.f);
}
inline float dense(float detail, float covered, float clear) {
    float local_density=clamp(covered/max(clear,.001f),0.f,1.f);
    float t=min(detail,local_density);
    return min(pow(t,8.f),.97f);
}
inline float remaining(float detail, float strands) {
    float expected=strands*(strands/.97f);
    return (detail-expected)/(1.f-expected);
}
