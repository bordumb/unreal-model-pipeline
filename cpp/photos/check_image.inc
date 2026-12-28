// Interpolate and normalize model pixels identically on CPU and Metal.
// Shared detector resize, landmark crop and embedding alignment. CPU and
// Metal use the same tap coordinates and rounding rules.
inline void photo_pixel(PHOTO_SRC unsigned char *img, PHOTO_DST float *out, PHOTO_SRC int *params, int n) {
    int edge = params[0], x = n % edge, y = n / edge;
    int row = params[1], left = params[2], w = params[3], h = params[4];
    int kind = params[5], out_w = params[6], out_h = params[7];
    bool valid = x < out_w && y < out_h;
    int a = 0, b = 0, c = 0, d = 0;
    if (valid) {
        PHOTO_SRC int *tx = params + 8 + 2 * x, *ty = params + 8 + 2 * (edge + y);
        if (kind != 2) {
            a = tx[0];
            b = ty[0];
            c = tx[1];
            d = ty[1];
        } else {
            int u = tx[0] + ty[0], v = tx[1] + ty[1];
            a = u >> 15;
            b = v >> 15;
            c = u & 32767;
            d = v & 32767;
        }
    }
    for (int k = 0; k < 3; k++) {
        int value = 0;
        if (valid) {
            int src[4];
            for (int i = 0; i < 4; i++) {
                int xx = a + (i & 1), yy = b + (i >> 1);
                // Detector and replicated border retries use nearest edge
                // colour. Landmark alignment uses a black virtual canvas.
                int pad_x = params[8 + 4 * edge], pad_y = params[9 + 4 * edge];
                bool inside = kind == 0 || (xx >= -pad_x && xx < w + pad_x && yy >= -pad_y && yy < h + pad_y);
                xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                src[i] = inside ? img[3 * (yy * row + left + xx) + k] : 0;
            }
            if (kind == 0) {
                int top = (src[0] * (32768 - c) + src[1] * c + 16384) >> 15;
                int bottom = (src[2] * (32768 - c) + src[3] * c + 16384) >> 15;
                value = (top * (32768 - d) + bottom * d + 16384) >> 15;
            } else if (kind == 1) {
                float tx = float(c) / 16777216.f, ty = float(d) / 16777216.f;
                float p = src[0] + tx * (src[1] - src[0]), q = src[2] + tx * (src[3] - src[2]);
                value = int(rint(p + (q - p) * ty));
            } else {
                int top = src[0] * (32768 - c) + src[1] * c;
                int bottom = src[2] * (32768 - c) + src[3] * c;
                value = int((float(top) * (32768 - d) + float(bottom) * d) / 1073741824.f + 0.5f);
            }
        }
        out[n + k * edge * edge] =
            kind == 1 ? float(value) : (float(value) - 127.5f) * (kind == 0 ? 1.f / 128.f : 1.f / 127.5f);
    }
}
