// Integrate visible fibre lengths over 1 mm cells and fit root multiplicities.
#include "comb.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
namespace {
constexpr double cell = .1, most = .97;
struct Hit {
    int root, at;
    float hides, say;
};
struct Grid {
    int w, h;
    double scale;
    explicit Grid(const Photo &v) {
        scale = cell * v.near;
        require(scale > 0 && std::isfinite(scale) && v.w / scale < 8192 && v.h / scale < 8192,
                "invalid hair scale");
        w = int(std::ceil(v.w / scale));
        h = int(std::ceil(v.h / scale));
    }
    cv::Mat net(const cv::Mat &picture, cv::Size size = {}) const {
        cv::Mat src, dst;
        picture.convertTo(src, CV_32F);
        bool back = size.width != 0;
        if (!back) {
            size = {w, h};
            cv::GaussianBlur(src, src, {}, scale / 2.5);
        }
        double c = back ? 1 / scale : scale;
        // Older OpenCV warpAffine quantizes weights to 1/32 pixels. Use
        // full float coordinates so repeated density corrections do not
        // amplify that quantization into changes in strand counts.
        float scale = c, bias = c / 2 - .5;
        auto pos = [&](int i, int n) {
            return std::clamp(std::fma(scale, float(i), bias), 0.f, float(n - 1));
        };
        dst.create(size, CV_32F);
        F xs(size.width);
        for (int i = 0; i < size.width; i++)
            xs[i] = pos(i, src.cols);
        for (int j = 0; j < size.height; j++) {
            float y = pos(j, src.rows);
            auto a = src.ptr<float>(int(y)), b = src.ptr<float>(std::min(int(y) + 1, src.rows - 1));
            auto d = dst.ptr<float>(j);
            for (int i = 0; i < size.width; i++) {
                int l = int(xs[i]), r = std::min(l + 1, src.cols - 1);
                float t = xs[i] - l;
                float top = std::fma(t, a[r] - a[l], a[l]);
                float low = std::fma(t, b[r] - b[l], b[l]);
                d[i] = std::fma(y - int(y), low - top, top);
            }
        }
        return dst;
    }
    void filter(D &cells) const {
        cv::Mat m(h, w, CV_64F, cells.data());
        cv::GaussianBlur(m, m, {9, 9}, 1, 1, cv::BORDER_REFLECT);
    }
    F asked(const Photo &v, const cv::Mat &strands) const {
        auto image = smooth(net(strands.empty() ? v.cover : strands), 1.);
        if (!strands.empty()) {
            F out(w * h);
            for (int i = 0; i < w * h; i++)
                out[i] = -std::log1p(-std::clamp(image.ptr<float>()[i], 0.f, float(most)));
            return out;
        }
        F out(w * h);
        for (int i = 0; i < w * h; i++) {
            float c = image.ptr<float>()[i], t = std::clamp((c - .05f) / .45f, 0.f, 1.f);
            out[i] = -std::log(1.f - std::clamp(c * (t * t * (3 - 2 * t)), 0.f, float(most)));
        }
        return out;
    }
};

// The count of pieces comes from all projected segments, including hidden
// ones. Only the unoccluded pieces contribute to a cell. Emit in part order
// so reductions follow the same floating point order as the photo fit.
template <class Sink>
void density(const Grid &grid, const Photo &view, const Bundle &b, const V *pose, bool mirror, Sink sink) {
    struct Segment {
        float x, y, dx, dy, far;
        double share;
    };
    int k = b.steps, n = b.count(), count = n * (k - 1);
    std::vector<Segment> pieces(count);
    F lengths(count);
    each(
        n,
        [&](int i) {
            float x = 0, y = 0;
            bool visible = false;
            double run = 0;
            for (int j = 0; j < k; j++) {
                int t = i * k + j;
                auto p = view.at(mirror ? flip(pose[t]) : pose[t]);
                bool ok = p[2] < view.read(view.far, p, 1e5) + .1;
                float u = p[0] / grid.scale, v = p[1] / grid.scale;
                if (j) {
                    int index = i * (k - 1) + j - 1;
                    float dx = u - x, dy = v - y, d = std::sqrt(dx * dx + dy * dy);
                    lengths[index] = d;
                    run += length(b.p[t] - b.p[t - 1]);
                    pieces[index] = {x, y, dx, dy, float(run), visible && ok ? d * (b.width[i] / cell) : 0};
                }
                x = u;
                y = v;
                visible = ok;
            }
        },
        128);
    double q = percentile(lengths, .95);
    require(std::isfinite(q) && q <= INT32_MAX, "invalid projected strand length");
    int parts = std::max(1, int(std::ceil(q)));
    for (int part = 0; part < parts; part++) {
        float t = (part + .5) / parts;
        for (int index = 0; index < count; index++) {
            const auto &p = pieces[index];
            if (p.share <= 0)
                continue;
            float x = p.x + p.dx * t, y = p.y + p.dy * t;
            if (x >= 0 && x < grid.w && y >= 0 && y < grid.h)
                sink(index / (k - 1), int(y) * grid.w + int(x), float(p.share / parts), p.far);
        }
    }
}

struct Request {
    Grid grid;
    F want;
    std::vector<Hit> hits;
    double share;
    D error, amount, weight;
    Request(const Photo &v, const Bundle &b, const V *pose, bool mirror, const std::optional<Knot> &knot,
            const cv::Mat &strands)
        : grid(v), want(grid.asked(v, strands)), share(mirror ? .5 : 1.), error(grid.w * grid.h),
          amount(b.count()), weight(b.count()) {
        cv::Mat bun;
        if (knot && v.name == "side")
            bun = grid.net(knot->shown);
        density(grid, v, b, pose, mirror, [&](int root, int at, float hides, float far) {
            float say = hides * std::exp(-far / 1.2f);
            if (!bun.empty() && bun.ptr<float>()[at] >= .5f)
                say = 0;
            hits.push_back({root, at, hides, say});
            weight[root] += say;
        });
    }
    void measure(const D &many) {
        std::fill(error.begin(), error.end(), 0.);
        std::fill(amount.begin(), amount.end(), 0.);
        for (auto &hit : hits)
            error[hit.at] += hit.hides * many[hit.root];
        grid.filter(error);
        for (size_t i = 0; i < error.size(); i++) {
            double lack = std::log((want[i] + .02f) / (error[i] + .02));
            error[i] = want[i] > .95 * -std::log(1 - most) && lack < 0 ? 0 : lack;
        }
        for (auto &hit : hits)
            amount[hit.root] += hit.say * error[hit.at];
    }
};
} // namespace

I Comb::chosen(const I &pool) const {
    Random chance(5);
    auto b = hairs(pool, chance).first;
    auto t = Clock::now();
    auto poses = carry(b.p);
    Points roots;
    int n = pool.size();
    for (int i = 0; i < n; i++) {
        b.width[i] = WIDE * fine(pool[i]);
        roots.push_back(g.p[pool[i]]);
    }
    auto near = neighbourhoods(roots);
    std::vector<Request> views;
    for (size_t i = 0; i < g.views.size(); i++) {
        auto &v = g.views[i];
        const V *pose = poses.data() + i * b.p.size();
        auto strands = rest.empty() ? cv::Mat{} : rest[i];
        views.emplace_back(v, b, pose, false, g.knot, strands);
        if (v.name == "side")
            views.emplace_back(v, b, pose, true, g.knot, strands);
    }
    event(ctx, "hair.requests", t);
    t = Clock::now();
    D many(n, (g.knot ? 30000. : 60000.) / n);
    // Weights do not change with the residual. Each view has separate
    // accumulators and the reduction always follows the input view order.
    D sure(n, 1e-6);
    for (auto &v : views)
        for (int i = 0; i < n; i++)
            sure[i] += v.share * v.weight[i];
    for (int iteration = 0; iteration < 12; iteration++) {
        D total(n);
        std::vector<std::exception_ptr> errors(views.size());
        skin::parallel(views.size(), [&](int i) {
            try {
                views[i].measure(many);
            } catch (...) {
                errors[i] = std::current_exception();
            }
        });
        for (auto &e : errors)
            if (e)
                std::rethrow_exception(e);
        for (auto &v : views)
            for (int i = 0; i < n; i++)
                total[i] += v.share * v.amount[i];
        D next(n);
        for (int i = 0; i < n; i++)
            next[i] = std::clamp(many[i] * std::exp(.8 * total[i] / sure[i]), 0., 12.);
        for (int i = 0; i < n; i++) {
            double sum = 0;
            for (int j : near[i])
                sum += next[j];
            many[i] = .5 * next[i] + .5 * (sum / 12);
        }
    }
    double sum = std::accumulate(many.begin(), many.end(), 0.);
    double limit = g.knot ? 55000 : 110000;
    require(sum > 0 && std::isfinite(sum), "invalid root density");
    if (sum > limit)
        for (double &x : many)
            x *= limit / sum;
    Random rounding(6);
    I result;
    for (int i = 0; i < n; i++)
        result.insert(result.end(), int(many[i] + rounding.unit()), pool[i]);
    event(ctx, "hair.multiplicity", t);
    return result;
}

std::vector<cv::Mat> Comb::drawn(const Bundles &bundles, std::vector<cv::Mat> *coverage) const {
    auto t = Clock::now();
    std::vector<D> total;
    for (auto &v : g.views) {
        Grid grid(v);
        total.emplace_back(grid.w * grid.h, 0.);
    }
    for (auto &b : bundles) {
        if (!b.count())
            continue;
        auto poses = carry(b.p);
        for (size_t i = 0; i < g.views.size(); i++) {
            auto &v = g.views[i];
            Grid grid(v);
            D sum(grid.w * grid.h);
            density(grid, v, b, poses.data() + i * b.p.size(), false,
                    [&](int, int at, float hides, float) { sum[at] += hides; });
            grid.filter(sum);
            for (size_t j = 0; j < sum.size(); j++)
                total[i][j] += sum[j];
        }
    }
    std::vector<cv::Mat> result;
    for (size_t i = 0; i < g.views.size(); i++) {
        auto &v = g.views[i];
        Grid grid(v);
        for (double &s : total[i])
            s = 1 - std::exp(-s);
        auto hidden = grid.net(cv::Mat(grid.h, grid.w, CV_64F, total[i].data()), v.far.size());
        if (coverage)
            hidden.convertTo(coverage->emplace_back(), CV_64F);
        cv::Mat mask = ((hidden > .5) | (v.far < 1e4)) & 1;
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, round_(FINE, v.near));
        result.push_back(mask);
    }
    event(ctx, "hair.coverage", t);
    return result;
}

Target::Target(const Photo &v) : want(outline(v)), px(v.near) {
    cv::Mat skin, inner;
    cv::morphologyEx(want, rim, cv::MORPH_GRADIENT, cv::Mat::ones(3, 3, CV_8U));
    cv::dilate(v.hair & (v.cover > .5), skin, cv::Mat::ones(9, 9, CV_8U));
    cv::erode(cv::Mat::ones(want.size(), CV_8U), inner, cv::Mat::ones(9, 9, CV_8U), {-1, -1}, 1,
              cv::BORDER_CONSTANT, 0);
    rim &= skin & inner;
    cv::dilate(rim, near, round_(1.5, v.near));
}

Gap Target::apart(const cv::Mat &have) const {
    double area = px * px;
    double missing = cv::countNonZero((want > have) & near) / area;
    double extra = cv::countNonZero((have > want) & near) / area;
    auto distance = beyond(have, px);
    D edge;
    for (int y = 0; y < rim.rows; y++)
        for (int x = 0; x < rim.cols; x++)
            if (rim.at<unsigned char>(y, x))
                edge.push_back(std::abs(distance.at<double>(y, x)));
    return {missing, extra, edge.empty() ? 0 : percentile(edge, .95)};
}
} // namespace hair
