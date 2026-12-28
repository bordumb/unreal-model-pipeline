// Refine the photographed knot edge against observed contrast to the wall, independent of skin paint.
#include "comb.hpp"
#include "bun.hpp"
#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace hair {
namespace {
// Two angular samples per direction in the knot estimator. Keep the
// measured angle across the 0/2pi seam and leave hidden transitions alone.
constexpr int ways = 144;
using Radial = std::array<double, ways>;
double sector(V d) {
    double f = std::atan2(d[1], d[0]) / (2 * pi);
    return (f - std::floor(f)) * ways;
}
double linear(const Radial &table, double r) {
    int i = int(r);
    double t = r - i;
    return table[i % ways] * (1 - t) + table[(i + 1) % ways] * t;
}
double brightness(double u) { return u < .0031308 ? 12.92 * u : 1.055 * std::pow(u, 1. / 2.4) - .055; }
cv::Mat light(const Photo &v) {
    cv::Mat luma(v.h, v.w, CV_64F);
    each(v.w * v.h, [&](int i) {
        const V p = v.colour.ptr<V>()[i];
        luma.ptr<double>()[i] = brightness(.2126 * p[0] + .7152 * p[1] + .0722 * p[2]);
    });
    double sigma = std::max(.5, .035 * v.near);
    cv::GaussianBlur(luma, luma, {0, 0}, sigma);
    return luma;
}
// Find an inside-to-outside transition in an exposed sector. Require a
// labelled background behind it and sustained contrast on both sides.
// Ambiguous close hairs against the ear and neck are not silhouette evidence.
double shift(const Photo &v, const cv::Mat &luma, V center, V ray, double radius) {
    if (radius < .65 * v.near)
        return 0;
    V p = center + ray * radius;
    auto sample = [&](double r) { return v.read(luma, p + ray * r, -1); };
    double span = std::min(.7 * v.near, .35 * radius);
    D inner, outer;
    for (double s = .60 * span; s < 1.4 * span; s += .5) {
        auto a = p - ray * s, b = p + ray * s;
        if (v.read(v.hair, a, 0) > .5)
            inner.push_back(sample(-s));
        if (v.read(v.area, b, 1) < .5)
            outer.push_back(sample(s));
    }
    if (inner.size() < .4 * span || outer.size() < .4 * span)
        return 0;
    auto dark = percentile(inner), bright = percentile(outer);
    if (std::abs(bright - dark) < .15)
        return 0;
    auto coverage = [&](double d) { return (sample(d) - dark) / (bright - dark); };
    double a = coverage(-span), best = INFINITY, dt = 0;
    for (double d = -span + .5; d < span; d += .5) {
        double b = coverage(d);
        if (b > .5 && a <= .5) {
            double t = d + .5 * (.5 - b) / (b - a);
            double reach = std::max(1., .1 * v.near);
            if (std::abs(t) < best && coverage(t - reach) < .33 && coverage(t + reach) > .67 &&
                v.read(v.far, p + ray * t, 0) > 1e4) {
                dt = t;
                best = std::abs(t);
            }
        }
        a = b;
    }
    return dt;
}

Radial shape(const Photo &v, V mid, const Bundle &outer, std::span<const V> posed) {
    std::array<D, ways> samples;
    for (const V &p : posed) {
        auto d = v.at(p) - mid;
        samples[int(sector(d) + .5) % ways].push_back(std::hypot(d[0], d[1]));
    }
    auto lum = light(v);
    Radial delta{}, ratio{};
    int active = 0;
    double magnitude = 0;
    for (int i = 0; i < ways; i++) {
        auto &a = samples[i];
        if (a.size() < 16)
            continue;
        double theta = i * 2 * pi / ways;
        auto at = a.begin() + size_t(.995 * (a.size() - 1));
        std::nth_element(a.begin(), at, a.end());
        double r = *at;
        double dr = shift(v, lum, mid, {std::cos(theta), std::sin(theta), 0}, r);
        if (!dr)
            continue;
        ++active;
        magnitude += std::abs(dr);
        delta[i] = std::clamp(dr / r, -.22, .08);
    }
    // Smooth the displacement field, including the boundary to hidden
    // arcs. Each fiber remains uncut, with depth and UV unchanged.
    for (int i = 0; i < ways; i++) {
        double weight = 0;
        for (int k = -5; k <= 5; k++) {
            double w = std::exp(-.5 * square(k / 1.55));
            ratio[i] += w * delta[(i + k + ways) % ways];
            weight += w;
        }
        ratio[i] /= weight;
    }
    std::printf("sweep %d fibers, %d/%d wall rays, mean abs residual %.4f px\n", outer.count(), active, ways,
                magnitude / std::max(1, active));
    return ratio;
}
// The tied-hair fit scores the dense knot. The swept scalp strands that
// feed it can overshoot too. Trim only against confirmed background.
void trim_visible_tips(const Comb &comb, const Photo &view, const cv::Mat &distance,
                       Bundle &tips, const char *layer) {
    auto carried = comb.carry(tips.p);
    auto posed = std::span<const V>(carried).subspan(tips.p.size());
    D stop(tips.count());
    each(tips.count(), [&](int i) {
        auto line = posed.subspan(size_t(i) * tips.steps, tips.steps);
        stop[i] = supported_tip(line, [&](V p) {
            V point = view.at(p);
            return view.read(view.area, point, 1) < .5 && view.read(view.far, point, 0) > 1e4 &&
                   view.read(distance, point) > .35 * view.near;
        });
    }, 128);
    if (std::all_of(stop.begin(), stop.end(), [&](double n) { return n == tips.steps - 1; }))
        return;
    cut(tips, stop);
    Bundle supported(tips.steps);
    for (int i = 0; i < tips.count(); i++)
        if (stop[i] >= .3)
            supported.append(tips, i, tips.p.data() + size_t(i) * tips.steps);
    auto trimmed = std::count_if(stop.begin(), stop.end(), [&](double n) { return n < tips.steps - 1; });
    std::printf("%s tips clipped to photographed silhouette: %ld; dropped at root: %d\n",
                layer, static_cast<long>(trimmed), tips.count() - supported.count());
    tips = std::move(supported);
}
} // namespace

void sweep(const Comb &comb, Bundles &out) {
    auto &g = comb.g;
    if (!g.knot || g.views.size() != 2 || out.size() != 6 || !out[3].count())
        return;
    auto t = Clock::now();
    const auto &v = g.views[1];
    require(v.name == "side", "missing side view");
    V center = v.at(g.knot->mid);
    auto x = axis(v.cam, 0), y = axis(v.cam, 1);
    Radial ratio{};
    for (int b = 3; b <= 5; b++) {
        auto &layer = out[b];
        auto posed = comb.carry(layer.p);
        auto points = std::span<const V>(posed).subspan(layer.p.size());
        if (b == 3)
            ratio = shape(v, center, layer, points);
        each(
            layer.count(),
            [&](int i) {
                V shift{};
                for (int j = 0; j < layer.steps; j++) {
                    int k = i * layer.steps + j;
                    if (!j || b != 5) {
                        auto p = v.at(points[k]);
                        V u = p - center;
                        double f = linear(ratio, sector(u));
                        shift = (x * u[0] + y * u[1]) * (f * p[2] / v.cam.zoom);
                    }
                    layer.p[k] = layer.p[k] + shift;
                }
            },
            128);
    }
    cv::Mat outside, distance;
    cv::compare(v.hair, 0, outside, cv::CMP_EQ);
    cv::distanceTransform(outside, distance, cv::DIST_L2, 5);
    distance.convertTo(distance, CV_64F);
    trim_visible_tips(comb, v, distance, out[0], "swept");
    trim_visible_tips(comb, v, distance, out[1], "undercoat");
    trim_visible_tips(comb, v, distance, out[2], "loose");
    trim_visible_tips(comb, v, distance, out[5], "bun");
    event(comb.ctx, "hair.sweep", t);
}
} // namespace hair
