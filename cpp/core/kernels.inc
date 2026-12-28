// One source for CPU, Metal and CUDA. Every invocation owns its output.
// Buffers are flat float arrays except raster tile offsets and IDs (int).
FN float sat(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
#include "ear.inc"
#include "iris.inc"
FN void element(int i, int op, int n, int w, int h, int ch, int radius, READ float *a, READ float *b,
                READ float *c, READ float *d, WRITE float *out) {
    if (i >= n)
        return;
    // Tangent field relaxation. In each pass read only the previous
    // generation. The final pass projects without blending in the prior.
    if (op == 13) {
        float v[3] = {};
        if (radius > 0) {
            for (int k = 0; k < w; ++k) {
                int at = int(b[i * w + k]) * 3;
                for (int j = 0; j < 3; ++j)
                    v[j] += a[at + j];
            }
            for (int j = 0; j < 3; ++j)
                v[j] /= float(w);
        } else
            for (int j = 0; j < 3; ++j)
                v[j] = a[3 * i + j];
        float dot = 0, length2 = 0;
        for (int j = 0; j < 3; ++j)
            dot += v[j] * c[3 * i + j];
        for (int j = 0; j < 3; ++j) {
            v[j] -= dot * c[3 * i + j];
            length2 += v[j] * v[j];
        }
        float length = SQRT(length2);
        for (int j = 0; j < 3; ++j) {
            float unit = v[j] / (length > 1e-9f ? length : 1e-9f);
            out[i * 3 + j] = radius > 0 ? unit * (1 - d[i * 4 + 3]) + d[i * 4 + j] : unit;
        }
        return;
    }
    if (op == 12) {
        int trial = i / radius, ray = i % radius;
        out[i] = iris_edge(a, b + (trial % 2) * w * h, w, h, c[4 * trial], c[4 * trial + 1], c[4 * trial + 2],
                           c[4 * trial + 3], d[2 * ray], d[2 * ray + 1]);
        return;
    }
    if (op == 10) {
        search_chunk(i, w, h, a, b, c, d, out);
        return;
    }
    if (op == 0) {
        int x = i % w, y = i / w, tile = (y / 8) * ((w + 7) / 8) + x / 8;
        READ int *offsets = (READ int *)b;
        READ int *ids = (READ int *)c;
        int winner = -1;
        float best = 0;
        for (int t = offsets[tile]; t < offsets[tile + 1]; ++t) {
            int id = ids[t];
            READ float *p = a + id * 10;
            float dx = float(x) - p[0], dy = float(y) - p[1];
            float u = dx * p[2] + dy * p[3], v = dx * p[4] + dy * p[5], s = 1 - u - v;
            float small = s < u ? s : u;
            small = small < v ? small : v;
            // Edge cases, poorly conditioned triangles and close overlaps
            // go to the double-precision predicate in raster.cpp.
            if (small < -p[9])
                continue;
            if (small <= p[9]) {
                winner = -2;
                break;
            }
            float iz = s * p[6] + u * p[7] + v * p[8];
            if (winner >= 0 && ABS(iz - best) <= 0.0005f * (iz + best)) {
                winner = -2;
                break;
            }
            if (iz > best) {
                best = iz;
                winner = id;
            }
        }
        ((WRITE int *)out)[i] = winner;
    } else if (op == 1) {
        // a = xyz, b = bone indices, c = weights, d = row-major 3x4 transforms
        float sum[3] = {0, 0, 0};
        for (int k = 0; k < w; k++) {
            float f = c[i * w + k];
            if (f == 0)
                continue;
            int bone = int(b[i * w + k]);
            if (bone < 0 || bone >= h)
                continue;
            for (int j = 0; j < 3; j++) {
                READ float *r = d + bone * 12 + j * 4;
                sum[j] += f * (r[0] * a[i * 3] + r[1] * a[i * 3 + 1] + r[2] * a[i * 3 + 2] + r[3]);
            }
        }
        for (int j = 0; j < 3; j++)
            out[i * 3 + j] = sum[j];
    } else if (op == 2) {
        // Irradiance of one panel sample or one ambient direction.
        float x = d[0], y = d[1], z = d[2], scale = 1;
        if (w) {
            x -= a[3 * i];
            y -= a[3 * i + 1];
            z -= a[3 * i + 2];
            float r2 = x * x + y * y + z * z;
            if (r2 <= 1e-20f) {
                out[i] = 0;
                return;
            }
            float k = 1 / SQRT(r2);
            x *= k;
            y *= k;
            z *= k;
            scale = 10000 / r2 * sat(-x * d[3] - y * d[4] - z * d[5], 0, 1);
        }
        out[i] = scale * c[i] * sat(x * b[i * 3] + y * b[i * 3 + 1] + z * b[i * 3 + 2], 0, 1);
    } else if (op == 3 || op == 4) {
        int x = i % w, y = i / w;
        for (int j = 0; j < ch; j++) {
            float sum = 0;
            for (int k = -radius; k <= radius; k++) {
                int size = op == 3 ? w : h, q = (op == 3 ? x : y) + k;
                if (size == 1)
                    q = 0;
                else {
                    int period = 2 * (size - 1);
                    q = ABS(q) % period;
                    if (q >= size)
                        q = period - q;
                }
                int src = op == 3 ? y * w + q : q * w + x;
                sum += a[src * ch + j] * b[k + radius];
            }
            out[i * ch + j] = sum;
        }
    } else if (op == 5) {
        out[i] = sat((a[i] + c[0]) / (b[i] + c[0]), c[1], c[2]);
    } else if (op == 6) {
        out[i] = a[i] * EXP(sat(b[i] * c[0], -d[i / ch], c[1]));
    } else if (op == 7) {
        // Each column is a unit response to a pull on one vertex.
        float sum = 0;
        for (int k = 0; k < w; k++)
            sum += a[k * n + i] * b[k];
        out[i] = sum;
    } else if (op == 8) {
        // Bilinear sampling with a clamped border.
        float x = sat(b[i * 2], 0, float(w - 1)), y = sat(b[i * 2 + 1], 0, float(h - 1));
        int u = int(x), v = int(y), right = u + 1 < w ? u + 1 : u, down = v + 1 < h ? v + 1 : v;
        x -= float(u);
        y -= float(v);
        for (int j = 0; j < ch; j++) {
            float top = a[(v * w + u) * ch + j] * (1 - x) + x * a[(v * w + right) * ch + j];
            float bot = a[(down * w + u) * ch + j] * (1 - x) + x * a[(down * w + right) * ch + j];
            out[i * ch + j] = (1 - y) * top + y * bot;
        }
    }
}
