// Compute distance transforms, landmark masks and tiled image operations.
#include "masks.hpp"
namespace skin {
void blocks(int count, std::function<void(int)> fn, int size) {
    require(count >= 0 && size > 0, "invalid batch extent");
    struct Tasks {
        std::function<void(int)> &f;
        int size;
    } tasks{fn, size};
    dispatch_apply_f((count + size_t(size) - 1) / size, DISPATCH_APPLY_AUTO, &tasks, [](void *p, size_t k) {
        auto &batch = *static_cast<Tasks *>(p);
        batch.f(int(k) * batch.size);
    });
}

void parallel(int count, std::function<void(int)> fn) { blocks(count, std::move(fn), 1); }
void each(int n, std::function<void(int)> fn, int size) {
    blocks(
        n,
        [&](int start) {
            for (int k = start; k < std::min(n, start + size); k++)
                fn(k);
        },
        size);
}

template <class T> T ramp(T x, double lo, double hi) {
    return std::clamp((x - T(lo)) / T(hi - lo), T(0), T(1));
}

Distance::Distance(int w, int h, const Indices &seeds, bool label) {
    constexpr int unit = 65536, diagonal = 91750, knight = 143976;
    int stride = w + 4, area = (w + 4) * (h + 4);
    require(w > 0 && h > 0 && w <= 16384 && h <= 16384, "bad mask size");
    Indices cost(area, INT_MAX / 2), src(label ? area : 0, -1);
    for (int i = 0; i < int(seeds.size()); i++) {
        int j = (2 + seeds[i] / w) * stride + 2 + seeds[i] % w;
        cost[j] = 0;
        if (label)
            src[j] = i;
    }
    const int delta[] = {-2 * stride - 1, -2 * stride + 1, -stride - 2, -stride - 1,
                         -stride,         -stride + 1,     -stride + 2, -1};
    const int weight[] = {knight, knight, knight, diagonal, unit, diagonal, knight, unit};
    for (int step : {1, -1}) {
        for (int y = step > 0 ? 0 : h - 1; y >= 0 && y < h; y += step) {
            int row = (y + 2) * stride + 2;
            for (int x = step > 0 ? 0 : w - 1; x >= 0 && x < w; x += step) {
                int k = row + x, best = cost[k], chosen = k;
                if (!best)
                    continue;
                for (int i = 0; i < 8; i++) {
                    int j = k + delta[i] * step, trial = cost[j] + weight[i];
                    if (trial < best) {
                        best = trial;
                        chosen = j;
                    }
                }
                cost[k] = best;
                if (label)
                    src[k] = src[chosen];
            }
        }
    }
    auto &out = label ? closest : value;
    const auto &map = label ? src : cost;
    out.resize(w * h);
    for (int y = 0; y < h; y++)
        std::copy_n(&map[(y + 2) * stride + 2], w, &out[y * w]);
}

float Distance::cm(int i, double px) const { return (float(value[i]) / 65536.f) / float(px); }

template <class T> std::vector<T> erode(const std::vector<T> &data, int w, int h, int radius) {
    std::vector<T> scratch(data.size()), out(data.size());
    each(w * h, [&](int k) {
        T v = data[k];
        int x = k % w;
        for (int i = std::max(-x, -radius); i <= std::min(w - 1 - x, radius); i++)
            v = std::min(v, data[k + i]);
        scratch[k] = v;
    });
    each(w * h, [&](int k) {
        T v = scratch[k];
        int y = k / w;
        for (int i = std::max(-y, -radius); i <= std::min(h - 1 - y, radius); i++)
            v = std::min(v, scratch[k + i * w]);
        out[k] = v;
    });
    return out;
}

std::vector<Point> hull(NSArray *array, int first, int end) {
    require([array isKindOfClass:NSArray.class] && end > first && end <= int(array.count),
            "missing facial landmarks");
    std::vector<XY> p;
    for (int i = first; i < end; i++) {
        NSArray *v = array[i];
        require([v isKindOfClass:NSArray.class] && v.count >= 2, "invalid landmark");
        XY q = {[v[0] floatValue], [v[1] floatValue]};
        require(std::abs(q[0]) <= 65535 && std::abs(q[1]) <= 65535, "invalid landmark");
        p.push_back(q);
    }
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    std::vector<XY> a;
    auto turn = [](XY u, XY v, XY w) {
        return double(v[0] - u[0]) * (w[1] - u[1]) - double(v[1] - u[1]) * (w[0] - u[0]);
    };
    for (int direction = 0; direction < 2; direction++) {
        auto start = a.size();
        for (auto v : p) {
            while (a.size() >= start + 2 && turn(a[a.size() - 2], a.back(), v) <= 0)
                a.pop_back();
            a.push_back(v);
        }
        if (a.size() > 1)
            a.pop_back();
        std::reverse(p.begin(), p.end());
    }
    std::vector<Point> points;
    for (auto v : a)
        points.push_back({int(std::nearbyint(v[0])), int(std::nearbyint(v[1]))});
    return points;
}

void patch(Bytes &mask, int w, int h, const std::vector<Point> &poly) {
    std::vector<int> left(h, w), right(h, -1);
    auto put = [&](int x, int y) {
        if (y >= 0 && y < h) {
            left[y] = std::min(left[y], x);
            right[y] = std::max(right[y], x);
        }
    };
    for (size_t i = 0; i < poly.size(); i++) {
        auto a = poly[i], b = poly[(i + 1) % poly.size()];
        if (a[0] > b[0])
            std::swap(a, b);
        int dx = b[0] - a[0], dy = std::abs(b[1] - a[1]), sign = b[1] < a[1] ? -1 : 1;
        int major = std::max(dx, dy), minor = std::min(dx, dy), error = major - 2 * minor;
        int x = a[0], y = a[1];
        for (int j = 0; j <= major; ++j) {
            put(x, y);
            if (dx >= dy || error < 0)
                x++;
            if (dy > dx || error < 0)
                y += sign;
            if (error < 0)
                error += 2 * major;
            error -= 2 * minor;
        }
        if (dy) {
            if (a[1] > b[1])
                std::swap(a, b);
            int64_t slope = ((int64_t(b[0]) - a[0]) * 131072 + dy) / (2 * dy);
            for (int j = 0; j < dy; j++)
                put(a[0] + int((j * slope + 32768) >> 16), a[1] + j);
        }
    }
    for (int y = 0; y < h; y++) {
        int l = std::max(0, left[y]), r = std::min(w - 1, right[y]);
        if (r >= l)
            std::fill_n(&mask[y * w + l], r - l + 1, 1);
    }
}

static void brows(Bytes &mask, NSDictionary *places, int w, int h) {
    for (auto [first, end] : {Point{43, 52}, Point{97, 106}})
        patch(mask, w, h, hull(places[@"marks"][@"at"], first, end));
}

static Bytes features(NSDictionary *places, int w, int h, bool ears) {
    Bytes mask(w * h);
    if (ears) {
        for (NSString *name in @[ @"ear_l", @"ear_r" ])
            if (places[name]) {
                NSArray *points = places[name][@"at"];
                patch(mask, w, h, hull(points, 0, int(points.count)));
            }
    } else {
        for (auto [first, end] : {Point{33, 43}, Point{87, 97}, Point{52, 72}, Point{72, 87}})
            patch(mask, w, h, hull(places[@"marks"][@"at"], first, end));
    }
    return mask;
}

Bytes feature_patch(NSDictionary *places, int w, int h, bool ears) {
    auto mask = features(places, w, h, ears);
    if (!ears)
        brows(mask, places, w, h);
    return mask;
}

Floats feature_mask(NSDictionary *places, int w, int h, double px, bool ears) {
    auto mask = features(places, w, h, ears);
    Floats out(w * h);
    auto extend = [&](double margin) {
        Indices seeds;
        for (int i = 0; i < w * h; i++)
            if (mask[i])
                seeds.push_back(i);
        if (!seeds.empty()) {
            Distance d(w, h, seeds, false);
            each(w * h, [&](int i) {
                out[i] = std::max(out[i], 1.f - ramp(d.cm(i, px), margin, margin + .1));
            });
        }
    };
    extend(.35);
    if (!ears) {
        // Brow hairs extend past the landmarks, particularly in profile.
        std::fill(mask.begin(), mask.end(), 0);
        brows(mask, places, w, h);
        extend(.7);
    }
    return out;
}

Floats brow_only_mask(NSDictionary *places, int w, int h, double px) {
    auto core_bits = features(places, w, h, false);
    Floats core(w * h), brow(w * h);
    auto spread = [&](const Bytes &src, Floats &dst, double margin, double feather) {
        Indices seeds;
        for (int i = 0; i < w * h; i++)
            if (src[i])
                seeds.push_back(i);
        if (!seeds.empty()) {
            Distance d(w, h, seeds, false);
            each(w * h, [&](int i) {
                dst[i] = 1.f - ramp(d.cm(i, px), margin, margin + feather);
            });
        }
    };
    spread(core_bits, core, .08, .06);
    Bytes brow_bits(w * h);
    brows(brow_bits, places, w, h);
    spread(brow_bits, brow, .85, .12);
    each(w * h, [&](int i) { brow[i] *= 1.f - core[i]; });
    return brow;
}

template float ramp(float, double, double);
template double ramp(double, double, double);
template Bytes erode(const Bytes &, int, int, int);
template Floats erode(const Floats &, int, int, int);
} // namespace skin
