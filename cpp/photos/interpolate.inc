// Fuse four bilinear expansions, confidence weighting and the colour fallback into one pixel pass.
struct Tap {
    int a, b;
    float fraction;
};
struct Pyramid {
    int stride;
    float mean[3];
};

inline void neighbourhood(MAT_IN float4 *levels, MAT_IN Tap *coords, MAT_OUT float *out, Pyramid p, int i) {
    int x = 4 * (i % p.stride);
    int y = 4 * (p.stride + i / p.stride);
    float4 rgb = {0, 0, 0, 0};
    float left = 1;
    for (int k = 0; k < 4 && left > 0; ++k) {
        Tap col = coords[x + k], row = coords[y + k];
        float4 a = levels[row.a + col.a] * (1 - col.fraction) + levels[row.a + col.b] * col.fraction;
        float4 b = levels[row.b + col.a] * (1 - col.fraction) + levels[row.b + col.b] * col.fraction;
        float4 value = a * (1 - row.fraction) + b * row.fraction;
        float take = left * clamp(value[3] / .1f, 0.f, 1.f);
        rgb += value * (take / max(value[3], 1e-6f));
        left -= take;
    }
    for (int c = 0; c < 3; c++)
        out[3 * i + c] = rgb[c] + left * p.mean[c];
}
