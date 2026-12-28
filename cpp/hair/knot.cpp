// Fit a knot between inward turns of the contour, then update its radial profile.
#include "hair/ground.hpp"
#include <opencv2/imgproc.hpp>
#include <set>

namespace hair {
namespace {
inline D kernel(double sigma) {
    int r = int(.5 + 4 * sigma);
    D k(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++)
        sum += k[i + r] = std::exp(-.5 * square(i / sigma));
    for (auto &v : k)
        v /= sum;
    return k;
}
inline int wrap(int i, int n) { return (i % n + n) % n; }
inline D circular(const D &src, double sigma) {
    auto weights = kernel(sigma);
    int r = int(weights.size()) / 2, n = int(src.size());
    D out(n);
    for (int i = 0; i < n; i++)
        for (int j = -r; j <= r; j++)
            out[i] += weights[r + j] * src[wrap(i + j, n)];
    return out;
}

Points boundary(const Photo &v) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(outline(v), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty())
        return {};
    auto &longest = *std::max_element(contours.begin(), contours.end(),
                                      [](const auto &a, const auto &b) { return a.size() < b.size(); });
    Points line;
    for (auto p : longest)
        line.push_back({double(p.x), double(p.y), 0.});
    return line;
}
struct Ellipse {
    cv::RotatedRect fit;
    V origin;
    double c, s;
    explicit Ellipse(cv::RotatedRect r)
        : fit(r), origin{r.center.x, r.center.y, 0.}, c(std::cos(r.angle * pi / 180)),
          s(std::sin(r.angle * pi / 180)) {}
    cv::Mat mask(const Photo &v, double factor) const {
        auto r = fit;
        r.size.width *= factor;
        r.size.height *= factor;
        cv::Mat result = cv::Mat::zeros(v.h, v.w, CV_8U);
        cv::ellipse(result, r, cv::Scalar(1), -1);
        return result;
    }
    double reach(double x, double y) const {
        return .5 * std::hypot(fit.size.width * (x * c + y * s), fit.size.height * (y * c - x * s));
    }
    double drawn(const Photo &v) const {
        double size = .575 * std::max(fit.size.width, fit.size.height), sum = 0, weight = 0;
        for (int i = 0; i < v.w * v.h; i++)
            if (v.hair.data[i]) {
                double x = origin[0] - i % v.w, y = origin[1] - i / v.w, r = x * x + y * y;
                if (r <= size * size)
                    continue;
                auto grain = v.grain.ptr<cv::Vec2d>()[i];
                sum += (grain[0] * (x * x - y * y) + grain[1] * 2 * x * y) / r;
                weight += std::hypot(grain[0], grain[1]);
            }
        return sum / std::max(weight, 1e-9);
    }
};
std::optional<Ellipse> estimate(Points line, double near) {
    if (line.size() < 4)
        return {};
    V first = line.front(), span = line.back() - first, centre{};
    if (length(span) < 1e-6)
        return {};
    for (auto p : line)
        centre = centre + p;
    centre = centre / double(line.size());
    V back = unit(first - centre + span * (dot(centre - first, span) / dot(span, span)), 1e-6) *
             (.45 * length(span));
    int count = int(line.size()) / 2;
    for (int i = 0; i < count; i++) {
        double f = double(i) / (count - 1);
        line.push_back(first + span * f + back * std::sin(pi * f));
    }
    std::vector<cv::Point2f> points;
    for (auto p : line)
        points.emplace_back(p[0], p[1]);
    Ellipse ellipse(cv::fitEllipse(points));
    double w = .5 * ellipse.fit.size.width, h = .5 * ellipse.fit.size.height;
    if (!(std::min(w, h) > near && std::max(w, h) < 7 * near && std::min(w, h) > .55 * std::max(w, h)))
        return {};
    D error;
    for (auto p : line) {
        V q = p - ellipse.origin;
        double u = (q[0] * ellipse.c + q[1] * ellipse.s) / w, v = (q[1] * ellipse.c - q[0] * ellipse.s) / h;
        error.push_back(std::abs(std::hypot(u, v) - 1));
    }
    return percentile(error, .9) < .15 ? std::optional(ellipse) : std::nullopt;
}
} // namespace

double Knot::swollen(V r) const {
    if (plane.empty())
        return 1.;
    double x = dot(r, plane[0]), y = dot(r, plane[1]);
    double f = std::atan2(y, x) / (2 * pi);
    f = (f - std::floor(f)) * 72;
    int j = int(f) % 72;
    f -= std::floor(f);
    return 1 +
           (swell[j] * (1 - f) + swell[(j + 1) % 72] * f - 1) * std::hypot(x, y) / std::max(length(r), 1e-9);
}
double Knot::deep(V p) const {
    V r = p - mid;
    r = r / swollen(r);
    double a = dot(r, axis);
    return std::sqrt(square(a / high) + std::max(0., dot(r, r) - a * a) / square(wide));
}
void Knot::mend(const Photo &v, const cv::Mat &want, const cv::Mat &have) {
    V right = hair::axis(v.cam, 0), down = hair::axis(v.cam, 1);
    plane = {right, down};
    bool fitted = std::any_of(swell.begin(), swell.end(), [](double x) { return x != 1.; });
    V center = v.at(mid);
    D known(72), logRatio(72);
    for (int j = 0; j < 72; j++) {
        double c = std::cos(j * pi / 36), s = std::sin(j * pi / 36);
        auto radius = [&](const cv::Mat &pixels) {
            for (double r = 0; r < 1.7 * std::max(high, wide) * v.near; r += .5)
                if (v.read(pixels, center + V{c * r, s * r, 0}) < .5)
                    return r;
            return std::numeric_limits<double>::quiet_NaN();
        };
        double delta = c * dot(axis, right) + s * dot(axis, down);
        double measured = fitted
                              ? radius(have)
                              : v.near / std::sqrt(square(delta / high) + (1 - square(delta)) / square(wide));
        double ratio = radius(want) / std::max(measured, 1.);
        if (std::isfinite(ratio)) {
            known[j] = 1;
            logRatio[j] = std::log(std::clamp(ratio, .6, 1.6));
        }
    }
    if (std::count(known.begin(), known.end(), 1.) < 4)
        return;
    auto a = circular(known, 2), b = circular(known, 8), x = circular(logRatio, 2), y = circular(logRatio, 8);
    for (int j = 0; j < 72; j++) {
        double sure = std::min(1., a[j] / .3),
               factor = sure * x[j] / std::max(a[j], 1e-6) + (1 - sure) * y[j] / std::max(b[j], 1e-6);
        swell[j] = std::clamp(swell[j] * std::exp(.8 * factor), .5, 1.8);
    }
}
std::optional<Knot> find_knot(const Photo &v) {
    auto line = boundary(v);
    int n = int(line.size()), leg = std::max(1, int(.7 * v.near));
    if (n < 2 * leg)
        return {};
    cv::Mat mask;
    cv::dilate(v.hair, mask, cv::Mat::ones(9, 9, CV_8U));
    B hairy(n);
    int start = -1;
    for (int i = 0; i < n; i++) {
        int x = int(line[i][0]), y = int(line[i][1]);
        hairy[i] = mask.data[y * v.w + x] && x > 2 && y > 2 && x < v.w - 3 && y < v.h - 3;
        if (!hairy[i] && start < 0)
            start = i;
    }
    if (start < 0)
        return {};
    std::rotate(line.begin(), line.begin() + start, line.end());
    std::rotate(hairy.begin(), hairy.begin() + start, hairy.end());
    for (int k = 0; k < 2; k++) {
        D values;
        for (auto q : line)
            values.push_back(q[k]);
        auto z = circular(values, .12 * v.near);
        for (int i = 0; i < n; i++)
            line[i][k] = z[i];
    }
    D turns(n), hairTurns;
    for (int i = 0; i < n; i++) {
        V a = line[i] - line[wrap(i - leg, n)], b = line[(i + leg) % n] - line[i];
        turns[i] = std::atan2(cross(a, b)[2], dot(a, b)) * 180 / pi;
        if (hairy[i])
            hairTurns.push_back(turns[i]);
    }
    if (hairTurns.empty())
        return {};
    double sign = percentile(hairTurns);
    if (!sign)
        return {};
    if (sign < 0)
        for (auto &x : turns)
            x = -x;
    std::set<int> cuts, marks;
    for (int i = 0; i < n; i++) {
        if (hairy[i] && turns[i] < -32 &&
            turns[i] == *std::min_element(turns.begin() + std::max(0, i - leg),
                                          turns.begin() + std::min(n, i + leg))) {
            cuts.insert(i);
            marks.insert(i);
        }
        if (i && hairy[i] != hairy[i - 1])
            cuts.insert(i);
    }
    if (hairy.back())
        cuts.insert(n);
    std::optional<Ellipse> best;
    double score = 0;
    for (int i : cuts)
        for (int j : cuts)
            if (j - i >= 2 * leg && (marks.count(i) || marks.count(j)) &&
                std::all_of(hairy.begin() + i, hairy.begin() + j, [](auto x) { return bool(x); })) {
                auto candidate = estimate(Points(line.begin() + i, line.begin() + j), v.near);
                if (!candidate)
                    continue;
                auto shape = candidate->mask(v, 1);
                double total = 0, free = 0;
                for (int k = 0; k < v.h * v.w; k++)
                    if (shape.data[k]) {
                        total++;
                        free += v.far.ptr<double>()[k] > 1e4;
                    }
                if (total > 0 && free / total > .5) {
                    double rank = (j - i + (j - i) / 2) * std::pow(free / total, 4);
                    if (rank > score && candidate->drawn(v) > .33) {
                        best = candidate;
                        score = rank;
                    }
                }
            }
    if (!best)
        return {};
    auto &e = *best;
    V x = axis(v.cam, 0), y = axis(v.cam, 1), z = axis(v.cam, 2);
    V ray =
        x * ((e.origin[0] - v.cam.mid[0]) / v.cam.zoom) + y * ((e.origin[1] - v.cam.mid[1]) / v.cam.zoom) + z;
    if (std::abs(ray[0]) < 1e-9)
        return {};
    V mid = v.cam.at + ray * (-v.cam.at[0] / ray[0]);
    double scale = v.cam.zoom / dot(mid - v.cam.at, z);
    auto shown = e.mask(v, 1.04), heart = e.mask(v, .7);
    double gx = 0, gy = 0;
    for (int k = 0; k < v.h * v.w; k++)
        if (heart.data[k]) {
            auto grain = v.grain.ptr<cv::Vec2d>()[k];
            gx += grain[0];
            gy += grain[1];
        }
    double phi = .5 * std::atan2(gy, gx), a = -std::sin(phi), b = std::cos(phi);
    V direction = unit(x * a + y * b);
    if (direction[0] * mid[0] + direction[1] * mid[1] + 1e-9 < 0)
        direction = direction * (-1.);
    cv::Mat near;
    int span = int(.5 * v.near);
    cv::dilate(shown, near, cv::Mat::ones(span, span, CV_8U));
    return Knot{mid,
                direction,
                e.reach(a, b) / scale,
                e.reach(b, -a) / scale,
                std::move(shown),
                std::move(near),
                D(72, 1.),
                {}};
}
} // namespace hair
