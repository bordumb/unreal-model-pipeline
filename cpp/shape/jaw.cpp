// Resolve small jaw-mask offsets from an unambiguous photographic edge.
#include "rim.hpp"
#include "front_jaw.hpp"

namespace solve {
// Project the local RGB profile onto the contrast between its two stable ends.
double crossing(const skin::Bytes &rgb, int width, Pair at, Pair unit) {
    int height = width > 0 ? int(rgb.size() / (3 * size_t(width))) : 0;
    auto pixel = [&](int x, int y) -> V {
        auto p = &rgb[3 * (size_t(y) * width + x)];
        return {double(p[0]), double(p[1]), double(p[2])};
    };
    constexpr int Half = 8, Span = 2 * Half;
    V strip[Span + 1];
    for (int k = 0; k <= Span; k++) {
        auto p = at + unit * (k - Half);
        if (p[0] < 0 || p[1] < 0 || p[0] >= width - 1 || p[1] >= height - 1)
            return NAN;
        int x = int(p[0]), y = int(p[1]);
        double a = p[0] - x, b = p[1] - y;
        auto lo = pixel(x, y) * (1 - a) + pixel(x + 1, y) * a;
        auto hi = pixel(x, y + 1) * (1 - a) + pixel(x + 1, y + 1) * a;
        strip[k] = lo * (1 - b) + hi * b;
    }
    auto bg = (strip[Span - 1] + strip[Span]) * .5, difference = (strip[0] + strip[1]) * .5 - bg;
    double norm2 = dot(difference, difference);
    if (norm2 < 32 * 32)
        return NAN;
    double prev = 0, offset = NAN;
    for (int k = 0; k <= Span; k++) {
        double level = dot(strip[k] - bg, difference) / norm2;
        if ((k < 2 && std::abs(level - 1) > .10) || (k > Span - 2 && std::abs(level) > .10) ||
            (k && level - prev >= .15))
            return NAN;
        if (k && (prev < .5) != (level < .5)) {
            double drop = prev - level;
            if (std::isfinite(offset) || drop < .18)
                return NAN;
            offset = k - Half - (.5 - level) / drop;
        }
        prev = level;
    }
    return offset;
}

// The same lower arc as the 106-point landmarks, clipped to the visible half in
// profile.
void refine_jaw(Line &curve, const Line &normals, const I &keep, const Line &marks, NSArray *sure,
                const skin::Bytes &rgb, int width, double px, double yaw, D *verified) {
    constexpr int arc[] = {14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32, 31, 30};
    int first = yaw >= 45 ? 10 : 0, last = yaw <= -45 ? 10 : 20;
    double cap = std::min(5.5, .22 * px);
    if (verified)
        verified->assign(curve.size(), NAN);
    D offsets(curve.size(), NAN);
    for (int i : keep) {
        if (num(sure[i]) < .8)
            continue;
        int nearest = first;
        double best = INFINITY;
        for (int k = first; k <= last; k++) {
            double d = length(curve[i] - marks[arc[k]]);
            if (d < best) {
                nearest = k;
                best = d;
            }
        }
        if (best > 1.1 * px)
            continue;
        auto tangent = marks[arc[std::min(last, nearest + 1)]] - marks[arc[std::max(first, nearest - 1)]];
        Pair facing = normal(Pair{-tangent[1], tangent[0]});
        if (dot(facing, normals[i]) < .8)
            continue;
        // keep contains only points with six full pixels of support and a valid
        // outward normal.
        double shift = crossing(rgb, width, curve[i], normals[i]);
        if (std::abs(shift) <= cap)
            offsets[i] = shift;
    }
    Line original = curve;
    for (int i : keep) {
        if (!std::isfinite(offsets[i]))
            continue;
        D nearby;
        for (int j = std::max(0, i - 2); j <= std::min(int(curve.size()) - 1, i + 2); j++)
            if (std::abs(offsets[j] - offsets[i]) <= .75 && length(original[j] - original[i]) <= .8 * px)
                nearby.push_back(offsets[j]);
        if (nearby.size() < 3)
            continue;
        std::sort(nearby.begin(), nearby.end());
        double median = .5 * (nearby[(nearby.size() - 1) / 2] + nearby[nearby.size() / 2]);
        curve[i] = curve[i] + normals[i] * median;
        if (verified)
            (*verified)[i] = median;
    }
}

// Camera, identity and attachments are already fitted. Apply only local
// adjustments supported by matched visible edges, retaining a unit rest prior.
void adjust_jaw(D &p, const I &skin, const std::vector<View> &views, const D &x) {
    struct Pull {
        V at, shift;
    };
    std::vector<Pull> pulls;
    for (int i = 0; i < int(views.size()); ++i) {
        auto &view = views[i];
        auto cam = view.cam(parameters(x, i));
        for (auto &sample : view.rim) {
            if (!std::isfinite(sample.jaw))
                continue;
            V mid = sample.spot.get(p.data());
            auto dir = sample.across;
            double gap = dot(sample.at - seen(cam, mid), dir) + sample.jaw;
            if (std::abs(gap) < .15)
                continue;
            double step = std::abs(gap) * local(cam, mid)[2] / cam.zoom;
            V axis = row(cam, 0) * dir[0] + row(cam, 1) * dir[1];
            pulls.push_back({mid, axis * std::copysign(std::min(.32, step), gap)});
        }
    }
    if (pulls.empty())
        return;
    for (int id : skin) {
        V vertex3 = vertex(p.data(), id), delta{};
        double total = 1;
        for (auto &pull : pulls) {
            auto d = vertex3 - pull.at;
            double r2 = dot(d, d) / (1.8 * 1.8);
            if (r2 >= 1.)
                continue;
            double a = 1. - r2, w = a * a * a;
            delta = delta + pull.shift * w;
            total += w;
        }
        for (int k = 0; k < 3; k++)
            p[id * 3 + k] += delta[k] / total;
    }
}

void correct_front_jaw(const StageContext &ctx, D &p, const Mesh &head, const std::vector<View> &views,
                       const D &x) {
    auto front = std::find_if(views.begin(), views.end(), [](const View &v) { return v.frontal(); });
    auto side = std::find_if(views.begin(), views.end(), [](const View &v) { return v.name == "side"; });
    if (front == views.end() || side == views.end())
        return;
    bool beard = fs::exists(ctx.home / "recipe.json") &&
                 [skin::json(ctx.home / "recipe.json")[@"beard_traits"] count] > 0;
    auto cam = front->cam(parameters(x, int(front - views.begin())));
    auto profile = side->cam(parameters(x, int(side - views.begin())));
    if (std::abs(cam.axes[6]) > .35 || std::abs(profile.axes[6]) < .85)
        return;
    auto photo = dict(skin::photos(ctx.home)[@"front"]);
    Line marks = line(photo[@"places"][@"marks"][@"at"]);
    front_jaw::Arc arc;
    if (marks.size() != arc.marks.size())
        return;
    for (size_t i = 0; i < marks.size(); i++)
        arc.marks[i] = {marks[i][0], marks[i][1]};
    if (arc.ipd() < 60 || arc.ipd() >= cam.width * .7)
        return;
    auto rgb = skin::image(skin::input_path(ctx.home, photo[@"photo"]), cam.width, cam.height);
    auto gray = arc.gray(cv::Mat(cam.height, cam.width, CV_8UC3, rgb.data()), cv::COLOR_RGB2GRAY);
    D z;
    match::raster(ctx, cam, head, p, z);
    front_jaw::Trial trial;
    cv::Mat depth(cam.height, cam.width, CV_64F, z.data());
    bool accept;
    if (beard) {
        std::puts("Measuring outer beard taper against the front silhouette.");
        accept = front_jaw::beard_fit(trial, ctx, head, p, cam, profile, arc, gray, depth);
    } else {
        trial.fit(ctx, head, p, cam, profile, arc, gray, depth);
        accept = trial.supported(arc.ipd()) && trial.improves();
    }
    std::printf("Front jaw %s: %zu anchors, %zu paired, %.2f -> %.2f px, profile changed %d pixels, peak skin tilt %.2f degrees.\n",
                accept ? "adjusted" : "retained", trial.anchors.size(), trial.before.size(),
                trial.before.empty() ? NAN : cv::mean(trial.before)[0],
                trial.after.empty() ? NAN : cv::mean(trial.after)[0], trial.sideChanged, trial.peakTilt);
    if (accept)
        p = std::move(trial.candidate);
}
} // namespace solve
