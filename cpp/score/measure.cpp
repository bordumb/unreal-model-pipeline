// Measure alignment, foreground and edge quality independently of rendering.
#include "measure.hpp"

namespace score {
void note(const StageContext &ctx, const std::string &key, Clock::time_point start, Timing t) {
    t.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    ctx.record("score." + key, t);
}

double sq(double v) { return v * v; }

int reflect(int i, int n) {
    int x = i % (2 * n);
    if (x < 0)
        x += 2 * n;
    return x < n ? x : 2 * n - 1 - x;
}

double quantile(double *p, int n, double fraction) {
    require(n > 0, "empty score statistic");
    double index = (n - 1) * fraction;
    int a = int(index);
    std::nth_element(p, p + a, p + n);
    double v = p[a];
    if (index == a)
        return v;
    return v + (*std::min_element(p + a + 1, p + n) - v) * (index - a);
}

double median(D &x) { return quantile(x.data(), int(x.size())); }

int Grid::count() const { return w * h; }

D Grid::blur(const D &source, double sigma) const {
    int r = int(4 * sigma + .5);
    D weights(r + 1);
    double sum = 0;
    for (int k = -r; k <= r; k++)
        sum += weights[std::abs(k)] = std::exp(-.5 * sq(k / sigma));
    for (auto &v : weights)
        v /= sum;
    D tmp(count()), out(count());
    auto filter = [&](const D &src, D &dst, int length, int step) {
        each(count(), [&](int i) {
            int x = i / step % length;
            double val = weights[0] * src[i];
            if (x >= r && x < length - r) {
                for (int j = 1; j <= r; j++)
                    val += weights[j] * (src[i - step * j] + src[i + step * j]);
            } else {
                int a = i - step * x;
                for (int j = 1; j <= r; j++)
                    val += weights[j] *
                           (src[a + step * reflect(x - j, length)] + src[a + step * reflect(x + j, length)]);
            }
            dst[i] = val;
        });
    };
    filter(source, tmp, h, w);
    filter(tmp, out, w, 1);
    return out;
}

V Grid::wall(const B &rgb) const {
    int k = std::max(8, w / 25);
    V result;
    for (int j = 0; j < 3; j++) {
        D samples;
        for (int y = 0; y < std::min(k, h); y++)
            for (int x = 0; x < std::min(k, w); x++) {
                samples.push_back(rgb[(y * w + x) * 3 + j]);
                samples.push_back(rgb[(y * w + w - 1 - x) * 3 + j]);
            }
        result[j] = median(samples);
    }
    return result;
}

template <class F> static void neighbours(int w, int count, int i, F fn) {
    int x = i % w;
    if (x > 0)
        fn(i - 1);
    if (x + 1 < w)
        fn(i + 1);
    if (i >= w)
        fn(i - w);
    if (i + w < count)
        fn(i + w);
}

B Grid::person(const B &rgb, V bg) const {
    B outside(count(), 1);
    D channel(count());
    for (int c = 0; c < 3; c++) {
        each(count(), [&](int i) { channel[i] = rgb[3 * i + c]; });
        auto values = blur(channel, .7);
        each(count(), [&](int i) {
            if (std::abs(values[i] - bg[c]) >= 9)
                outside[i] = 0;
        });
    }
    // A four-connected wall seeded from the top has no enclosed holes.
    // Keep only the largest four-connected component of its complement.
    I queue;
    auto mark = [&](int i) {
        if (outside[i] == 1) {
            outside[i] = 2;
            queue.push_back(i);
        }
    };
    for (int i = 0; i < w; i++)
        mark(i);
    for (size_t k = 0; k < queue.size(); k++)
        neighbours(w, count(), queue[k], mark);
    I biggest;
    auto visit = [&](int i) {
        if (outside[i] != 2) {
            outside[i] = 2;
            queue.push_back(i);
        }
    };
    for (int i = 0; i < count(); i++)
        if (outside[i] != 2) {
            queue.clear();
            visit(i);
            for (size_t k = 0; k < queue.size(); k++)
                neighbours(w, count(), queue[k], visit);
            if (queue.size() > biggest.size())
                biggest.swap(queue);
        }
    B mask(count());
    for (int i : biggest)
        mask[i] = 1;
    return mask;
}

D Grid::distance(const B &mask, bool to) const {
    constexpr int none = INT_MAX / 4;
    I rows(count(), none);
    parallel((w + 63) / 64, [&](int k) {
        for (int x = k * 64; x < std::min(w, (k + 1) * 64); x++) {
            int dist = none;
            for (int i = x; i < count(); i += w) {
                if (mask[i] == to)
                    dist = 0;
                else if (dist < none)
                    dist++;
                rows[i] = dist;
            }
            dist = none;
            for (int i = count() - w + x; i >= 0; i -= w) {
                if (mask[i] == to)
                    dist = 0;
                else if (dist < none)
                    dist++;
                rows[i] = std::min(rows[i], dist);
            }
        }
    });
    D out(count());
    parallel((h + 31) / 32, [&](int block) {
        I centers(w);
        D left(w);
        for (int y = block * 32; y < std::min(h, (block + 1) * 32); y++) {
            auto d = [&](int x) { return sq(rows[y * w + x]); };
            int top = -1;
            for (int x = 0; x < w; x++)
                if (rows[y * w + x] != none) {
                    double u = -INFINITY;
                    while (top >= 0) {
                        int old = centers[top];
                        u = (d(x) + sq(x) - d(old) - sq(old)) / (2 * (x - old));
                        if (u > left[top])
                            break;
                        top--;
                    }
                    centers[++top] = x;
                    left[top] = top ? u : -INFINITY;
                }
            int active = 0;
            for (int x = 0; x < w; x++) {
                if (top < 0) {
                    out[y * w + x] = std::sqrt(sq(y + 1) + sq(x));
                    continue;
                }
                while (active < top && left[active + 1] < x)
                    active++;
                int z = centers[active];
                out[y * w + x] = std::sqrt(sq(z - x) + d(z));
            }
        }
    });
    return out;
}

D Grid::spline(const D &src) const {
    int width = w + 24, height = h + 24;
    D c(width * height);
    each(width * height, [&](int i) {
        c[i] = src[std::clamp(i / width - 12, 0, h - 1) * w + std::clamp(i % width - 12, 0, w - 1)];
    });
    auto factor = [&](int n, int lines, int step, int jump) {
        D inv(n);
        inv[0] = .2;
        for (int k = 1; k < n; k++)
            inv[k] = 1. / ((k == n - 1 ? 5 : 4) - inv[k - 1]);
        parallel((lines + 15) / 16, [&](int batch) {
            for (int line = batch * 16; line < std::min(lines, (batch + 1) * 16); line++) {
                double *a = c.data() + line * jump;
                a[0] *= 6 * inv[0];
                for (int k = 1; k < n; k++)
                    a[k * step] = (6 * a[k * step] - a[(k - 1) * step]) * inv[k];
                for (int k = n - 2; k >= 0; k--)
                    a[k * step] -= inv[k] * a[(k + 1) * step];
            }
        });
    };
    factor(height, width, width, 1);
    factor(width, height, 1, width);
    return c;
}

XY Grid::shift(const B &photo, const B &render, const I &where) const {
    auto mono = [&](const B &rgb) {
        D plane(count());
        each(count(), [&](int i) { plane[i] = (rgb[3 * i] + rgb[3 * i + 1] + rgb[3 * i + 2]) / 3.; });
        return blur(plane, 1.);
    };
    auto a = mono(photo), b = mono(render), coeff = spline(b);
    D gradX(count()), gradY(count());
    each(count(), [&](int i) {
        int x = i % w, y = i / w;
        gradX[i] = (b[i + (x < w - 1)] - b[i - (x > 0)]) * (x && x < w - 1 ? .5 : 1.);
        gradY[i] = (b[i + (y < h - 1) * w] - b[i - (y > 0) * w]) * (y && y < h - 1 ? .5 : 1.);
    });
    int n = int(where.size());
    D magnitude(n), gx(n), gy(n), offset(n);
    XY move{};
    auto cubic = [](double x) {
        double y = 1 - x;
        return std::array<double, 4>{y * y * y / 6, (4 - 6 * x * x + 3 * x * x * x) / 6,
                                     (4 - 6 * y * y + 3 * y * y * y) / 6, x * x * x / 6};
    };
    for (int iter = 0; iter < 6; iter++) {
        double dx = -move[0], dy = -move[1];
        require(std::isfinite(dx) && std::isfinite(dy) && std::abs(dx) < INT_MAX / 4 &&
                    std::abs(dy) < INT_MAX / 4,
                "invalid registration displacement");
        int left = int(std::floor(dx)), top = int(std::floor(dy));
        double fx = dx - left, fy = dy - top;
        auto wx = cubic(fx), wy = cubic(fy);
        int stride = w + 24;
        each(n, [&](int k) {
            int i = where[k], x = i % w + left, y = i / w + top;
            int u = std::clamp(x, 0, w - 1), v = std::clamp(y, 0, h - 1);
            int corners = v * w + u, r = x >= 0 && x < w - 1, down = y >= 0 && y < h - 1 ? w : 0;
            auto sample = [&](const D &p) {
                return (p[corners] * (1 - fx) + p[corners + r] * fx) * (1 - fy) +
                       (p[corners + down] * (1 - fx) + p[corners + down + r] * fx) * fy;
            };
            gx[k] = sample(gradX);
            gy[k] = sample(gradY);
            const double *q =
                &coeff[(std::clamp(y, -11, h + 9) + 11) * stride + std::clamp(x, -11, w + 9) + 11];
            double value = 0;
            for (int j = 0; j < 4; j++, q += stride)
                value += wy[j] * (wx[0] * q[0] + wx[1] * q[1] + wx[2] * q[2] + wx[3] * q[3]);
            offset[k] = a[i] - value;
            magnitude[k] = std::abs(offset[k]);
        });
        double limit = quantile(magnitude.data(), n, .95);
        using Sum = std::array<double, 9>;
        std::vector<Sum> chunks((n + 4095) / 4096);
        parallel(int(chunks.size()), [&](int block) {
            Sum s{};
            for (int i = 4096 * block; i < std::min(n, 4096 * (block + 1)); i++)
                if (std::abs(offset[i]) <= limit) {
                    double x = gx[i], y = gy[i], o = offset[i];
                    s[0]++;
                    s[1] += x;
                    s[2] += y;
                    s[3] += o;
                    s[4] += x * x;
                    s[5] += y * y;
                    s[6] += x * y;
                    s[7] += o * x;
                    s[8] += o * y;
                }
            chunks[block] = s;
        });
        Sum sums{};
        for (auto s : chunks)
            for (int j = 0; j < 9; j++)
                sums[j] += s[j];
        auto [m, x, y, o, xx, yy, xy, ox, oy] = sums;
        xx -= x * x / m;
        yy -= y * y / m;
        xy -= x * y / m;
        ox -= x * o / m;
        oy -= y * o / m;
        double det = xx * yy - xy * xy;
        if (det > 1e-14 * sq(xx + yy)) {
            move[0] -= (ox * yy - oy * xy) / det;
            move[1] -= (oy * xx - ox * xy) / det;
        } else if (xx + yy > 1e-12) {
            move[0] -= ox / (xx + yy);
            move[1] -= oy / (xx + yy);
        }
    }
    return move;
}
} // namespace score
