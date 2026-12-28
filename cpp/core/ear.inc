// Contiguous image planes contain brightness, edge xy, tint xy and wall.
FN float at_image(READ float *im, int w, int h, int x, int y, int k) {
    return x < 0 || x >= w || y < 0 || y >= h ? 0 : im[(y * w + x) * 6 + k];
}
FN float lookup(READ float *im, int w, int h, float u, float v, int k) {
    int x = int(FLOOR(u)), y = int(FLOOR(v));
    float dx = u - x, dy = v - y;
    return (1 - dy) * ((1 - dx) * at_image(im, w, h, x, y, k) + dx * at_image(im, w, h, x + 1, y, k)) +
           dy * ((1 - dx) * at_image(im, w, h, x, y + 1, k) + dx * at_image(im, w, h, x + 1, y + 1, k));
}
// A work item returns five partial sums for one pose. Sum centred brightness
// around a fixed offset to limit cancellation over nearly flat areas.
FN void search_chunk(int i, int width, int height, READ float *im, READ float *points, READ float *matrices,
                     READ float *info, WRITE float *out) {
    int inner = int(info[0]), end_edge = inner + int(info[1]), count = end_edge + int(info[2]);
    int blocks = (count + 63) / 64, base = i % blocks * 64;
    READ float *m = matrices + (i / blocks) * 6;
    float totals[5] = {0, 0, 0, 0, 0};
    for (int j = base; j < base + 64 && j < count; j++) {
        READ float *p = points + 5 * j;
        float u = m[0] * p[0] + m[1] * p[1] + m[2], v = m[3] * p[0] + m[4] * p[1] + m[5];
        if (j < inner) {
            float y = lookup(im, width, height, u, v, 0) - 0.25f;
            totals[0] += y;
            totals[1] += y * y;
            totals[2] += y * p[2];
        } else if (j < end_edge) {
            float step =
                lookup(im, width, height, u, v, 1) * p[3] + lookup(im, width, height, u, v, 2) * p[4];
            float tint =
                lookup(im, width, height, u, v, 3) * p[3] + lookup(im, width, height, u, v, 4) * p[4];
            float e = step + 2 * ABS(tint);
            totals[3] += e / (ABS(e) + info[3]);
        } else
            totals[4] += ABS(lookup(im, width, height, u, v, 5) - p[2]);
    }
    for (int j = 0; j < 5; j++)
        out[i * 5 + j] = totals[j];
}
