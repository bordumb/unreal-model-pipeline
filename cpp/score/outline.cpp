// Measure boundary softness, coverage and eye discrepancies.
#include "measure.hpp"

namespace score {
V line_level(const Line &line, int first, int end) {
    V level{};
    for (int c = 0; c < 3; c++) {
        std::array<double, 24> samples{};
        for (int k = first; k < end; k++)
            samples[k - first] = line[k][c];
        level[c] = quantile(samples.data(), end - first);
    }
    return level;
}

V difference(const Line &line, V &outer) {
    auto inner = line_level(line, 17, 40);
    outer = line_level(line, 113, 129);
    for (int j = 0; j < 3; j++)
        inner[j] -= outer[j];
    return inner;
}

XY crossing(const Line &line) {
    V outer;
    auto delta = difference(line, outer);
    double d = std::max(1e-12, sq(delta[0]) + sq(delta[1]) + sq(delta[2]));
    std::array<double, 129> share;
    for (int k = 0; k <= 128; k++) {
        double f = 0;
        for (int j = 0; j < 3; j++)
            f += (line[k][j] - outer[j]) * delta[j];
        share[k] = f / d;
    }
    auto last = [&](double limit) {
        for (int k = 128; k >= 0; k--)
            if (share[k] >= limit) {
                if (k == 128)
                    break;
                return (k + (share[k] - limit) / std::max(share[k] - share[k + 1], 1e-9)) * .125 - 8.;
            }
        return std::numeric_limits<double>::quiet_NaN();
    };
    return {last(.5), last(.25) - last(.75)};
}

Outline edge(Grid g, const B &photo, const B &render, const B &him) {
    I rim;
    int seen = 0;
    for (int y = 10; y < g.h - 10; y++)
        for (int x = 10; x < g.w - 10; x++) {
            int i = y * g.w + x;
            if (him[i] && !(him[i - 1] && him[i + 1] && him[i - g.w] && him[i + g.w]) && seen++ % 3 == 0)
                rim.push_back(i);
        }
    if (rim.empty())
        return {{}, 0.};
    auto a = g.distance(him, false), b = g.distance(him, true);
    each(g.count(), [&](int i) { a[i] -= b[i]; });
    auto smooth = g.blur(a, 2.5);
    std::vector<Edge> rows(rim.size());
    B clear(rim.size()), valid(rim.size());
    parallel(int(rim.size()), [&](int z) {
        int i = rim[z], x = i % g.w, y = i / g.w;
        double dx = (smooth[i - 1] - smooth[i + 1]) * .5, dy = (smooth[i - g.w] - smooth[i + g.w]) * .5;
        double norm = std::max(1e-9, std::sqrt(dx * dx + dy * dy));
        dx /= norm;
        dy /= norm;
        Line raw, p, r;
        for (int k = 0; k <= 128; k++) {
            double t = k * .125 - 8, px = x + dx * t, py = y + dy * t;
            int u = int(px), v = int(py), index = 3 * (v * g.w + u);
            double fx = px - u, fy = py - v;
            for (int c = 0; c < 3; c++) {
                auto sample = [&](const B &src, bool light) {
                    auto get = [&](int j) {
                        auto s = src[index + c + j];
                        return light ? linear(s) : double(s);
                    };
                    return (get(0) * (1 - fx) + get(3) * fx) * (1 - fy) +
                           (get(3 * g.w) * (1 - fx) + get(3 * g.w + 3) * fx) * fy;
                };
                raw[k][c] = sample(photo, false);
                p[k][c] = sample(photo, true);
                r[k][c] = sample(render, true);
            }
        }
        V outer;
        V diff = difference(raw, outer);
        if (std::max({std::abs(diff[0]), std::abs(diff[1]), std::abs(diff[2])}) < contrast)
            return;
        clear[z] = 1;
        auto [pos, width] = crossing(p);
        auto [pos2, width2] = crossing(r);
        if (std::isfinite(pos) && std::isfinite(pos2) && std::isfinite(width) && std::isfinite(width2)) {
            valid[z] = 1;
            rows[z] = {x, y, pos2 - pos, width, width2};
        }
    });
    Outline out{{}, double(std::count(clear.begin(), clear.end(), 1)) / rim.size()};
    for (int i = 0; i < int(rim.size()); i++)
        if (valid[i])
            out.points.push_back(rows[i]);
    return out;
}

std::optional<double> eye_error(Grid g, const B &photo, const B &render, const Eyes &eyes) {
    if (eyes.spots.empty() || eyes.radius <= 0)
        return {};
    double worst = 0, r = eyes.radius;
    for (auto [x, y] : eyes.spots) {
        double gap = 0, amount = 0;
        int count = 0;
        for (int v = std::max(0, int(y - r)); v <= std::min(g.h - 1, int(y + r)); v++)
            for (int u = std::max(0, int(x - r)); u <= std::min(g.w - 1, int(x + r)); u++)
                if (sq((u - x) / r) + sq((v - y) / (.5 * r)) < 1) {
                    for (int j = 0; j < 3; j++) {
                        int k = 3 * (v * g.w + u) + j;
                        amount += linear(photo[k]);
                        gap += std::abs(linear(photo[k]) - linear(render[k]));
                        count++;
                    }
                }
        if (!count)
            return {};
        worst = std::max(worst, gap / std::max(amount, 1e-6 * count));
    }
    return worst;
}
} // namespace score
