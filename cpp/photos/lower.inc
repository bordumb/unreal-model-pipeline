// Bytes encode estimated exposed skin (0..254), with 255 meaning unobserved.
// Two spatial scales keep small gaps between locks without counting a single
// glint as a haircut. Integer arithmetic fixes rounding across CPU and GPU.
inline int lower_pixel(LOWER_INPUT pixels, int i, int w, int h, int r) {
    if (pixels[i] == 255) return 0;
    int x = i % w, y = i / w, sum = 0, weight = 0, support = 0;
    for (int dy = -r; dy <= r; ++dy) {
        if (y + dy < 0 || y + dy >= h) continue;
        for (int dx = -r; dx <= r; ++dx) {
            if (x + dx < 0 || x + dx >= w) continue;
            int v = pixels[i + dy*w + dx];
            if (v == 255) continue;
            int k = (r+1-abs(dx))*(r+1-abs(dy));
            sum += k*v;
            weight += k;
            if (v > 12) support += k;
        }
    }
    if (support * 5 < weight || weight < (r+1)*(r+1)) return 0;
    return (3 * ((sum + weight/2) / weight) + pixels[i] + 2) / 4;
}

// Q10 inputs and result. The square of the filtered signal estimates visible
// skin in linear light. Solve visible = gap * backing, allowing for root shadow.
// Limit the gain where the projected gap is tiny and leave denser backing
// where the groom is sparse. No global skin colour or exposure cutoff.
inline int lower_share(int signal, int coverage) {
    if (signal <= 20) return 0;
    int gap = 1024 - coverage;
    int transmission = (gap * (1024 - coverage / 2) + 512) / 1024;
    if (transmission < 128) transmission = 128;
    int skin = (signal * signal + transmission / 2) / transmission;
    int limit = 460 + (coverage * 500 + 512) / 1024;
    return skin < limit ? skin : limit;
}

// A skin-only feedback image lacks the strands that explain the reference
// darkness. Discount its residual wherever the backing solve has support.
inline int lower_guard(int share, int coverage) {
    int confidence = share * 8;
    if (confidence > 1024) confidence = 1024;
    int shadow = coverage * 2;
    if (shadow > 1024) shadow = 1024;
    return (shadow * confidence + 512) / 1024;
}
