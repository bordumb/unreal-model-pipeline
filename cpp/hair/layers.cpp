// Bend upper strands into the measured sections while retaining the fitted roots.
#include "layers.hpp"
#include <cstdlib>
#include <opencv2/imgproc.hpp>

namespace hair {
using namespace layer_math;
using cv::Mat;
using P = cv::Point2d;
std::vector<Layers> plan_layers(Comb &comb) {
    auto start = Clock::now();
    auto &g = comb.g;
    const char *trace_dir = std::getenv("LIKENESS_TRACE");
    comb.sweep_strength.assign(g.p.size(), 0.);
    std::vector<Layers> fields;
    for (size_t v = 0; v < g.views.size(); ++v) {
        auto &view = g.views[v];
        // Exclude the separate, skin-supported opening mask and the outer
        // silhouette.
        Mat dense = view.hair & view.clear & (view.cover > .90) & (comb.openings[v] < .02);
        auto field = measure_layers(view.colour, view.grain, dense, view.near);
        if (trace_dir && *trace_dir)
            layer_report(view, field, comb.openings[v], Path(trace_dir) / "diagnostics" / "hair");
        std::printf("%s: %zu major boundaries, %zu sub-locks, %d supported pixels\n", view.name.c_str(),
                    field.major.size(), field.minor.size(), cv::countNonZero(field.id));
        Mat support;
        (Mat(field.id > 0)).convertTo(support, CV_64F, 1. / 255);
        cv::GaussianBlur(support, support, {}, .56 * view.near);
        for (size_t i = 0; i < g.p.size(); ++i) {
            V n = g.held[v].second[i], p = g.held[v].first[i] + n * g.coat[i];
            if (view.name == "side" && p[0] * view.cam.at[0] < 0) {
                p = flip(p);
                n = flip(n);
            }
            auto q = view.at(p);
            if (view.front(p, n) < -.1 || q[2] >= view.read(view.far, q, 1e5) || view.read(dense, q) < .8)
                continue;
            comb.sweep_strength[i] = std::max(comb.sweep_strength[i], step(view.read(support, q), .04, .38));
        }
        fields.push_back(std::move(field));
    }
    event(comb.ctx, "hair.layers.plan", start);
    return fields;
}
void shape_layers(const Comb &comb, Bundle &top, const std::vector<Layers> &fields) {
    auto start = Clock::now();
    auto &g = comb.g;
    if (g.knot || !top.count())
        return;
    auto posed = comb.carry(top.p);
    const int k = top.steps;
    require(k >= 2 && k <= 34, "unsupported lock resolution");
    D votes(top.count(), 0.);
    Points change(top.p.size());
    for (size_t v = 0; v < g.views.size(); ++v) {
        auto &view = g.views[v];
        const auto &field = fields.at(v);
        auto right = axis(view.cam, 0), down = axis(view.cam, 1), depth = axis(view.cam, 2);
        each(
            top.count(),
            [&](int i) {
                auto line = posed.data() + v * top.p.size() + i * k;
                for (int mirror = 0; mirror <= (view.name == "side"); ++mirror) {
                    // Choose one pair of borders over the strand. Never switch guides
                    // at a crossing.
                    std::array<int, 34> labels{};
                    std::array<V, 34> deltas{};
                    int winning = 0, count = 0;
                    for (int j = 1; j < k; ++j) {
                        V q = view.at(mirror ? flip(line[j]) : line[j]);
                        cv::Point p(cvRound(q[0]), cvRound(q[1]));
                        if (!inside(field.id, p) || q[2] >= view.far.at<double>(p) - .15)
                            continue;
                        int id = field.id.at<int>(p);
                        if (!id)
                            continue;
                        V a = view.at(mirror ? flip(line[j - 1]) : line[j - 1]);
                        auto t = tangent(view.grain, p);
                        P d(q[0] - a[0], q[1] - a[1]);
                        double along = std::abs(t.dot(d)) / std::max(.5, cv::norm(d));
                        if (along < .78)
                            continue;
                        labels[j] = id;
                        auto m = field.shift.at<cv::Vec3f>(p);
                        auto delta = right * m[0] + down * m[1] + depth * m[2];
                        deltas[j] = mirror ? flip(delta) : delta;
                        int hits = std::count(labels.begin(), labels.begin() + j + 1, id);
                        if (hits > count) {
                            count = hits;
                            winning = id;
                        }
                    }
                    double score = count * (mirror ? .6 : 1.);
                    if (count < 3 || score <= votes[i])
                        continue;
                    votes[i] = score;
                    for (int j = 1; j < k; ++j) {
                        V sum{};
                        for (int l = std::max(1, j - 2); l <= std::min(k - 1, j + 2); ++l)
                            if (labels[l] == winning)
                                sum = sum + deltas[l] * (3 - std::abs(l - j));
                        change[i * k + j] = sum * (step(j, 0, 3) / 9.);
                    }
                }
            },
            128);
    }
    int moved = 0;
    // Anchor roots and preserve individual length variation. Reject a change
    // when it would put a strand outside the original dense patch in another
    // view.
    for (int i = 0; i < top.count(); ++i) {
        if (!votes[i])
            continue;
        double before = 0, after = 0;
        bool safe = true;
        for (int j = 1; j < k && safe; ++j) {
            int z = i * k + j;
            V old = top.p[z] - top.p[z - 1];
            before += length(old);
            after += length(old + change[z] - change[z - 1]);
            if (length(change[z]) < 1e-8)
                continue;
            for (size_t v = 0; v < g.views.size(); ++v) {
                const auto &view = g.views[v];
                V q = view.at(posed[v * top.p.size() + z] + change[z]);
                if (q[2] < view.read(view.far, q, 1e5) &&
                    (view.read(view.cover, q) < .88 || view.read(comb.openings[v], q) > .02))
                    safe = false;
            }
        }
        if (!safe || std::abs(after - before) > .04 * before)
            continue;
        for (int j = 1; j < k; ++j)
            top.p[i * k + j] = top.p[i * k + j] + change[i * k + j];
        ++moved;
    }
    std::printf("upper locks: %d of %d fibres guided\n", moved, top.count());
    event(comb.ctx, "hair.layers.guide", start);
}
// Grow only the short missing layer beside the ear. Measure the deficit from
// the groom itself, before head depth is unioned into its silhouette.
void fill_temples(const Comb &comb, Bundles &out, bool silver) {
    auto start = Clock::now();
    auto &g = comb.g;
    if (g.views.size() != 2 || g.views[1].name != "side" || g.views[0].name != "front")
        return;
    const auto &side = g.views[1], &front = g.views[0];
    std::vector<Mat> projected;
    comb.drawn(out, &projected);
    const Mat &hidden = projected.at(1);
    auto observed = temple_support(side.hair, side.clear, side.cover, comb.openings[1], side.near);
    Mat frontSilver, pale;
    if (silver) {
        frontSilver = silver_support(front.colour, front.hair, front.clear, comb.openings[0], front.near);
        cv::dilate(frontSilver, frontSilver, round_(.16, front.near));
        Mat neutral = silver_support(side.colour, side.hair, side.clear, comb.openings[1], side.near);
        cv::dilate(neutral, pale, round_(.14, side.near));
        cv::GaussianBlur(pale, pale, {}, .09 * side.near);
        pale.setTo(0, (side.clear == 0) | (comb.openings[1] > .02));
        cv::max(observed, pale, observed);
        // Suppress tiny holes between adjacent wisps.
        cv::Mat continuous;
        cv::morphologyEx(neutral, continuous, cv::MORPH_CLOSE, round_(.18, side.near));
        cv::GaussianBlur(continuous, continuous, {}, .09 * side.near);
        continuous.setTo(0, (side.clear == 0) | (comb.openings[1] > .02));
        cv::max(observed, continuous, observed);
    }
    auto support = [&](V q) { return side.read(observed, q); };
    Mat insideDepth, outsideDepth, inward;
    cv::distanceTransform(side.hair, insideDepth, cv::DIST_L2, 5);
    cv::distanceTransform(side.hair == 0, outsideDepth, cv::DIST_L2, 5);
    cv::subtract(insideDepth, outsideDepth, inward, cv::noArray(), CV_64F);
    inward /= side.near;
    cv::GaussianBlur(inward, inward, {}, .12 * side.near);
    // Estimate point spacing on the fitted scalp. Multiple hairs can use the
    // same neighbourhood, but each point represents a different surface area.
    double meanArea = g.area / g.p.size();
    Random rng(silver ? 89 : 97);
    constexpr int k = 8;
    Bundle kept(k);
    for (auto &ear : g.ears) {
        if (ear.empty())
            continue;
        double sign = ear.front()[0] > 0 ? 1 : -1;
        double low = INFINITY, high = -INFINITY, ahead = -INFINITY;
        for (auto p : ear) {
            low = std::min(low, p[2]);
            high = std::max(high, p[2]);
            ahead = std::max(ahead, p[1]);
        }
        double h = high - low;
        if (h <= 0)
            continue;
        auto project = [&](V p) { return sign * side.cam.at[0] < 0 ? flip(p) : p; };
        D weights(g.p.size()), radius(g.p.size());
        for (size_t i = 0; i < g.p.size(); ++i) {
            V p = g.p[i];
            double f = (p[1] - ahead) / h, u = (p[2] - high) / h;
            double taper = step(f, -.34, -.09) * step(-f, -.8, -.52) * step(u, silver ? -.67 : -.56, -.35) *
                           step(-u, -.99, -.57);
            if (taper == 0 || sign * p[0] <= 0 || sign * g.n[i][0] < .5)
                continue;
            V a = project(g.held[1].first[i]), n = project(g.held[1].second[i]);
            V q = side.at(a);
            double missing = temple_deficit(support(q), side.read(hidden, q), side.read(comb.openings[1], q));
            if (silver)
                missing = std::max(missing, step(side.read(pale, q), .10, .65) *
                                                (1. - step(side.read(hidden, q), .35, .88)));
            if (missing <= 0)
                continue;
            double r = g.tree.query<12>(p).d.back();
            double area = std::clamp(pi * r * r / (11 * meanArea), .3, 2.);
            radius[i] = std::min(.32, .89 * r);
            double depth = side.read(inward, q);
            double weight =
                silver ? std::sqrt(missing) * (1 - step(depth, .1, .8)) : temple_weight(missing, depth);
            weights[i] = area * taper * weight * side.sees(a, n, .16);
        }
        double area = meanArea * std::accumulate(weights.begin(), weights.end(), 0.);
        if (area < .18)
            continue;
        int count = std::min(14000, int(std::round((silver ? 460 : 860) * area)));
        auto roots = rng.sample(weights, count);
        Bundle b(k, count);
        for (int i = 0; i < count; ++i) {
            int r = roots[i];
            V offset{rng.normal(), rng.normal(), rng.normal()};
            auto [p, n, index] = g.near(g.p[r] + lay(offset, g.n[r]) * (radius[r] * std::sqrt(rng.unit())));
            auto q = side.at(project(p + g.held[1].first[index] - g.p[index]));
            double core = silver ? support(q) : step(side.read(inward, q), -.16, .47);
            double slope = .14 + .8 * step((p[2] - high) / h, -.39, .57) + .10 * rng.normal();
            double drift = silver ? .33 * rng.normal() : 0.;
            V dir = lay({0, -(silver ? .54 : 1.) * slope + drift, -1}, n);
            if (silver) {
                // Follow the local photographed lock while keeping the downward
                // growth prior where pale individual hairs cannot be resolved.
                auto [guide, strength] = side.along(project(p + g.held[1].first[index] - g.p[index]),
                                                    project(n), project(dir));
                double w = .72 * step(strength, .04, .45) * step(dot(project(guide), dir), .1, .75);
                dir = unit(dir * (1.-w) + project(guide) * w);
            }
            double len = (.44 + .44 * rng.unit()) * (.58 + .42 * core), lift = .036 + .048 * rng.unit();
            if (silver) {
                len *= 1.32 + 1.08 * rng.unit();
                lift += .18 * rng.unit();
            }
            for (int j = 0; j < k; ++j) {
                double t = double(j) / (k - 1);
                b.p[i * k + j] = p + dir * (t * len) +
                                 n * (-.003 + lift * t + .082 * std::sin(pi * t / 1.22)) +
                                 cross(n, dir) * (drift * .43 * std::sin(pi * t));
            }
            b.width[i] = WIDE * (.83 + .47 * rng.unit()) * (.81 + .19 * core);
            b.tint[i] = g.tone * std::exp(.25 * rng.normal());
            if (silver) {
                // Keep silver sideburns wispy enough for warm temple skin to show
                // through while varying opacity across ridges and valleys.
                b.width[i] *= .50;
                // Preserve measured high-albedo tips through the stochastic grey mix.
                const int x = cvRound(q[0]), y = cvRound(q[1]);
                if (x >= 0 && x < side.w && y >= 0 && y < side.h) {
                    auto c = side.colour.at<V>(y, x);
                    double gray = (.21 * c[0] + .72 * c[1] + .07 * c[2]);
                    double light = step(gray, .044, .22) * step(side.read(pale, q), .08, .65);
                    b.width[i] *= .55 + .70 * step(gray, .09, .52);
                    if (rng.unit() < light)
                        b.tint[i].fill(.87 + .13 * rng.unit());
                }
            }
        }
        auto posed = comb.carry(b.p);
        D stop;
        Bundle region(k);
        for (int i = 0; i < count; i++) {
            int last = -1;
            double threshold = silver ? .09 + .24 * rng.unit() : .22 + .4 * rng.unit();
            for (int j = 0; j < k; j++) {
                int z = i * k + j;
                V q = side.at(project(posed[b.p.size() + z]));
                V f = front.at(posed[z]);
                if (support(q) < threshold ||
                    (f[2] < front.read(front.far, f, 1e5) + .03 &&
                     ((front.read(front.empty, f, 1.) > .09 &&
                       !(silver && (front.read(frontSilver, f) > .08 ||
                                    (side.read(pale, q) > .21 && front.read(front.empty, f, 1.) < 1.25)))) ||
                      front.read(comb.openings[0], f) > .02)))
                    break;
                last = j;
            }
            if (last < 3)
                continue;
            stop.push_back(last);
            region.append(b, i, b.p.data() + i * k);
        }
        cut(region, stop);
        kept.join(region);
        std::printf("temple %.2f cm2 effective deficit, %d of %d short fibres supported\n", area,
                    region.count(), count);
    }
    if (kept.count())
        out.push_back(std::move(kept));
    event(comb.ctx, silver ? "hair.layers.silver" : "hair.layers.temples", start);
}
// Use a single 3D curve for all cameras. Compact only the upper fibres
// supported by projected locks. The root, lower backing and temple bundles
// never participate in this solve.
void dress_crown(Comb &comb, Bundles &bundles, const std::vector<Layers> &fields, bool fill_roof) {
    Bundle &top = bundles.front();
    std::vector<Crown> surfaces;
    auto t = Clock::now();
    auto &g = comb.g;
    if (g.knot || top.count() == 0 || fields.size() != g.views.size())
        return;
    int k = top.steps;
    require(k > 2 && k <= 34, "unsupported crown sample count");
    auto pose = comb.carry(top.p);
    Points rim(top.p.size()), combing(top.p.size());
    struct Bound {
        V n{};
        double lower = 0;
    };
    std::vector<std::vector<Bound>> limits(fields.size(), std::vector<Bound>(top.p.size()));
    double ear = -INFINITY;
    for (auto &e : g.ears)
        for (V p : e)
            ear = std::max(ear, p[2]);
    if (!std::isfinite(ear))
        return;
    for (size_t v = 0; v < fields.size(); ++v) {
        const auto &view = g.views[v];
        auto surface = crown_map(view, fields[v], comb.openings[v], crown_limit(g, view));
        comb.crown_bands.push_back(surface.relief);
        surfaces.push_back(surface);
        Mat dx, dy;
        cv::Sobel(surface.distance, dx, CV_64F, 1, 0, 3, view.near / 8);
        cv::Sobel(surface.distance, dy, CV_64F, 0, 1, 3, view.near / 8);
        auto right = axis(view.cam, 0), down = axis(view.cam, 1), depth = axis(view.cam, 2);
        each(
            top.count(),
            [&](int i) {
                int first = i * k;
                if (top.p[first][2] < ear + 1.)
                    return;
                const V *line = pose.data() + v * top.p.size() + first;
                bool mirror = view.name == "side" && view.cam.at[0] * line[0][0] < 0;
                auto reflect = [&](V p) { return mirror ? flip(p) : p; };
                // Vary the final depth along each lock, never by screen pixel.
                double offset = .02 + .21 * step(top.width[i] / WIDE, .63, 1.22);
                V a = view.at(reflect(line[0]));
                for (int j = 1; j < k; j++) {
                    int z = first + j;
                    V q = view.at(reflect(line[j]));
                    P travel(q[0] - a[0], q[1] - a[1]);
                    a = q;
                    cv::Point p(cvRound(q[0]), cvRound(q[1]));
                    if (!inside(surface.distance, p) || q[2] >= view.far.at<double>(p) - .14 ||
                        comb.openings[v].at<double>(p) > .02)
                        continue;
                    double w =
                        surface.weight.at<float>(p) * step(j, 1, 4) * step(top.p[z][2] - ear, 2.5, 4.4);
                    double d = view.read(surface.distance, q, 2.);
                    double scale = q[2] / view.cam.zoom;
                    auto normal = right * dx.at<double>(p) + down * dy.at<double>(p);
                    // A point can be on the contour of one view and buried in
                    // another. Allow no extra spread outside either silhouette.
                    if (d < 1.1 && length(normal) > .55)
                        limits[v][z] = {reflect(unit(normal)),
                                        std::max(-.93, std::min(0., .03 - d) * scale * view.near)};
                    if (w <= 0)
                        continue;
                    double r = crown_compression(d, offset);
                    if (length(normal) > .55 && std::abs(r) > .001) {
                        V direction = reflect(unit(normal));
                        // A second view may only correct the residual along its own normal.
                        rim[z] = rim[z] + direction * ((r * scale * view.near - dot(rim[z], direction)) * w);
                    }
                    if (d < .45 || view.cover.at<double>(p) < .92)
                        continue;
                    double contrast = surface.relief.at<float>(p);
                    auto along = tangent(view.grain, p);
                    P across(-along.y, along.x);
                    double advance = cv::norm(travel);
                    if (advance < 1. || std::abs(travel.dot(along)) < .72 * advance)
                        continue;
                    double pull = -std::clamp(travel.dot(across) * scale, -.24, .24) * .56 * w;
                    V delta = reflect((right * across.x + down * across.y) * pull - depth * (contrast * .50));
                    if (length(delta) > length(combing[z]))
                        combing[z] = delta;
                }
            },
            128);
    }
    int moved = 0;
    for (int i = 0; i < top.count(); ++i) {
        int z = i * k;
        std::array<V, 34> move{};
        double old = 0, now = 0, amount = 0;
        for (int j = 1; j < k; ++j) {
            int pos = z + j;
            auto delta = [&](int a) { return rim[a] + combing[a]; };
            V change = delta(pos) * .72 + (delta(pos - 1) + delta(std::min(pos + 1, z + k - 1))) * .14;
            change = change * step(j, 1, 3);
            for (int pass = 0; pass < 3; pass++)
                for (const auto &view : limits) {
                    const auto &edge = view[pos];
                    double miss = edge.lower - dot(change, edge.n);
                    if (miss > 0)
                        change = change + edge.n * miss;
                }
            move[j] = change;
            amount = std::max(amount, length(change));
            V line = top.p[pos] - top.p[pos - 1];
            old += length(line);
            now += length(line + move[j] - move[j - 1]);
        }
        if (amount < .001 || old < .05)
            continue;
        double limit = std::min(1., .14 * old / std::max(1e-6, std::abs(now - old)));
        for (int j = 1; j < k; j++)
            top.p[z + j] = top.p[z + j] + move[j] * limit;
        ++moved;
    }
    std::printf("crown: %d of %d fibres aligned to the measured sweep\n", moved, top.count());
    event(comb.ctx, "hair.layers.crown", t);
    if (moved == 0 && !fill_roof)
        return;
    // Use the fitted strand projection to add a small family behind a
    // guide only where the photo calls for more hair against background.
    t = Clock::now();
    std::vector<Mat> covered;
    comb.drawn(bundles, &covered);
    auto aligned = comb.carry(top.p);
    D need(top.count());
    for (size_t v = 0; v < g.views.size(); v++) {
        const auto &view = g.views[v];
        const auto &surface = surfaces[v];
        double roof_limit = fill_roof && view.name == "front" ? crown_limit(g, view) : 0.;
        each(
            top.count(),
            [&](int i) {
                if (top.p[i * k][2] < ear + 2.)
                    return;
                V *p = aligned.data() + v * top.p.size() + i * k;
                bool mirror = view.name == "side" && view.cam.at[0] * p[0][0] < 0;
                double best = 0, total = 0;
                for (int j = 2; j < k; ++j) {
                    V q = view.at(mirror ? flip(p[j]) : p[j]);
                    cv::Point u(cvRound(q[0]), cvRound(q[1]));
                    if (!inside(view.far, u) || view.far.at<double>(u) < 1e4 || view.hair.at<uchar>(u) == 0 ||
                        comb.openings[v].at<double>(u) > .02)
                        continue;
                    double d = surface.distance.at<double>(u);
                    double target = view.cover.at<double>(u);
                    double roof_weight = .78 * step((roof_limit - u.y) / view.near, .1, 1.4);
                    double w = std::max(roof_weight, double(surface.weight.at<float>(u)));
                    double amount = w * backing_demand(target, covered[v].at<double>(u), d);
                    best = std::max(best, amount);
                    total += amount;
                }
                need[i] = std::max(need[i], .70 * best + .30 * std::min(7., total / 2));
            },
            128);
    }
    double sum = std::accumulate(need.begin(), need.end(), 0.);
    if (sum > 1.) {
        double factor = std::min(2.2, .27 * top.count() / sum);
        Random chance(137);
        Bundle extra(k);
        for (int i = 0; i < top.count(); i++) {
            int n = int(factor * need[i] + chance.unit());
            if (n == 0)
                continue;
            const V *p = top.p.data() + i * k;
            auto nn = g.n[g.tree.query<1>(p[0]).ids[0]];
            for (int l = 0; l < n; l++) {
                V spread{chance.normal(), chance.normal(), chance.normal()};
                auto dir = unit(spread);
                V scatter = lay(spread, nn) * (.045 * std::sqrt(chance.unit()));
                V tip = dir * (.245 * std::sqrt(chance.unit())) - nn * (.062 * chance.unit());
                V bend = cross(nn, dir) * (.078 * chance.normal());
                for (int j = 0; j < k; ++j) {
                    double u = double(j) / (k - 1);
                    extra.p.push_back(p[j] + scatter * (1 - u) + tip * step(u, 0., .8) +
                                      bend * std::sin(pi * u));
                }
                extra.width.push_back(WIDE * (.89 + .33 * chance.unit()));
                extra.tint.push_back(top.tint[i] * std::exp(.16 * chance.normal()));
            }
        }
        auto held = comb.carry(extra.p);
        Bundle keep(k);
        for (int i = 0; i < extra.count(); ++i) {
            bool valid = true;
            for (size_t v = 0; v < g.views.size() && valid; v++) {
                const auto &view = g.views[v];
                bool mirror = view.name == "side" && view.cam.at[0] * extra.p[i * k][0] < 0;
                for (int j = 0; j < k; j++) {
                    V p = held[v * extra.p.size() + i * k + j];
                    V q = view.at(mirror ? flip(p) : p);
                    if (q[2] > view.read(view.far, q, 1e5) + .04)
                        continue;
                    if (view.read(surfaces[v].distance, q, -1.) < -.025 ||
                        view.read(comb.openings[v], q) > .02 || view.read(view.empty, q) > .06) {
                        valid = false;
                        break;
                    }
                }
            }
            if (valid)
                keep.append(extra, i, extra.p.data() + k * i);
        }
        std::printf("crown backing: %d of %d supported fibres\n", keep.count(), extra.count());
        if (keep.count())
            bundles.push_back(std::move(keep));
    }
    event(comb.ctx, "hair.layers.backing", t);
}
namespace {
I roof(const cv::Mat &mask, int bottom) {
    I row(mask.cols, mask.rows);
    for (int x = 0; x < mask.cols; ++x)
        for (int y = 0; y + 2 < bottom; ++y)
            if (mask.at<uchar>(y, x) && mask.at<uchar>(y + 1, x) && mask.at<uchar>(y + 2, x)) {
                row[x] = y;
                break;
            }
    return row;
}

int crown_gap(const cv::Mat &want, const cv::Mat &have, const I &upper, int depth) {
    int missing = 0;
    for (int x = 0; x < want.cols; ++x)
        for (int y = upper[x]; y < std::min(want.rows, upper[x] + depth); ++y)
            missing += want.at<uchar>(y, x) && !have.at<uchar>(y, x);
    return missing;
}
} // namespace

bool fit_crown_roof(const Comb &comb, Bundles &bundles) {
    const auto &g = comb.g;
    if (g.views.size() != 2 || g.views[0].name != "front" || g.views[1].name != "side" || bundles.size() < 2)
        return false;
    auto begin = Clock::now();
    std::vector<I> wanted;
    for (const auto &view : g.views) {
        int bottom = std::clamp(int(crown_limit(g, view)), 0, view.h);
        cv::Mat observed = outline(view) & (view.hair != 0);
        wanted.push_back(roof(observed, bottom));
    }
    const auto &front = g.views[0];
    const auto &side = g.views[1];
    const auto before = comb.drawn(bundles);
    const auto fitted = roof(before.front(), std::clamp(int(crown_limit(g, front)), 0, front.h));
    const int band = cvRound(1.8 * front.near);
    const int missing = crown_gap(outline(front), before.front(), wanted[0], band);
    if (missing < .22 * front.near * front.near)
        return false;

    std::array<Points, 2> incoming;
    for (int layer = 0; layer != 2; ++layer) {
        auto &bundle = bundles[layer];
        if (!bundle.count())
            continue;
        incoming[layer] = bundle.p;
        const auto pose = comb.carry(bundle.p);
        each(bundle.count(), [&](int i) {
            const size_t base = size_t(i) * bundle.steps;
            bool mirrored = side.cam.at[0] * pose[base + bundle.p.size()][0] < 0;
            for (int j = 1; j < bundle.steps; ++j) {
                const size_t index = base + j;
                const V p = pose[index], q = front.at(p);
                int x = cvRound(q[0]);
                if (x < 0 || x >= front.w || fitted[x] == front.h || wanted[0][x] == front.h)
                    continue;
                double need = (fitted[x] - wanted[0][x] - 1.) / front.near;
                double below = (q[1] - fitted[x]) / front.near;
                double rise = std::clamp(need, 0., 1.8) * (1. - step(below, .12, 2.7)) * step(j, 0, 4);
                if (rise < .01)
                    continue;
                V turned = pose[index + bundle.p.size()];
                if (mirrored)
                    turned = flip(turned);
                V a = side.at(turned), b = side.at(turned + V{0, 0, rise});
                int s = cvRound(b[0]);
                if (s < 0 || s >= side.w || wanted[1][s] == side.h)
                    continue;
                if (a[1] > b[1])
                    rise *= std::clamp((a[1] - wanted[1][s] - .08 * side.near) / (a[1] - b[1]), 0., 1.);
                bundle.p[index][2] += rise;
            }
        }, 128);
    }

    const Target front_target(front), side_target(side);
    const double front_extra = front_target.apart(before[0]).extra;
    const double side_extra = side_target.apart(before[1]).extra;
    bool keep = false;
    for (int pass = 0; pass != 3; ++pass) {
        if (pass)
            for (int layer = 0; layer != 2; ++layer)
                for (size_t i = 0; i < incoming[layer].size(); ++i)
                    bundles[layer].p[i] = bundles[layer].p[i] * .7 + incoming[layer][i] * .3;
        const auto after = comb.drawn(bundles);
        const int remaining = crown_gap(front_target.want, after.front(), wanted[0], band);
        const double excess = side_target.apart(after[1]).extra - side_extra;
        const double added = front_target.apart(after[0]).extra - front_extra;
        keep = remaining < .96 * missing && excess < .45 && added < .45;
        std::printf("crown roof: front gap %d to %d px, extra front %.3f and side %.3f cm2 (%s)\n",
                    missing, remaining, added, excess, keep ? "kept" : "rejected");
        if (keep)
            break;
    }
    if (!keep)
        for (int layer = 0; layer != 2; ++layer)
            if (!incoming[layer].empty())
                bundles[layer].p.swap(incoming[layer]);
    event(comb.ctx, "hair.crown.roof", begin);
    return keep;
}
} // namespace hair

namespace hair {
// Inverse projection for deficits left after roof fitting. Each target borrows
// an existing nearby guide. The opposite camera can veto the complete curve.
void support_volume(const Comb &comb, Bundles &out) {
    const auto &g = comb.g;
    auto start = Clock::now();
    std::vector<Mat> cover;
    comb.drawn(out, &cover);
    const Bundle &top = out.front();
    const int k = top.steps;
    const auto pose = comb.carry(top.p);
    Bundle added(k);
    Random rng(73);
    std::vector<Mat> border;
    for (const auto &v : g.views)
        border.push_back(-beyond(outline(v), v.near));
    for (size_t v = 0; v < g.views.size(); v++) {
        const auto &view = g.views[v];
        double px = view.near, limit = crown_limit(g, view);
        Mat donors = Mat::zeros(view.h, view.w, CV_8U);
        std::vector<I> options(view.w * view.h);
        auto mirror = [&](V p) { return view.name == "side" && p[0] * view.cam.at[0] < 0; };
        for (int i = 0; i < top.count(); i++) {
            int first = i * k;
            bool flip_side = mirror(top.p[first]);
            for (int j = 3; j < k; j++) {
                V p = pose[v * top.p.size() + first + j];
                V q = view.at(flip_side ? flip(p) : p);
                cv::Point u(cvRound(q[0]), cvRound(q[1]));
                if (!inside(donors, u) || u.y > limit + px || q[2] > view.far.at<double>(u) + .04 ||
                    view.hair.at<uchar>(u) == 0 || comb.openings[v].at<double>(u) > .02)
                    continue;
                donors.at<uchar>(u) = 1;
                options[u.y * view.w + u.x].push_back(first + j);
            }
        }
        if (!cv::countNonZero(donors))
            continue;
        I nearest = closest(donors);
        Mat edge;
        cv::distanceTransform(view.hair, edge, cv::DIST_L2, 5);
        D weight(nearest.size());
        for (int y = 0; y < std::min(view.h, int(limit)); y++)
            for (int x = 0; x < view.w; x++) {
                cv::Point u(x, y);
                int id = y * view.w + x, d = nearest[id];
                double reach = std::hypot(x - d % view.w, y - d / view.w) / px;
                if (reach > 1.42 || comb.openings[v].at<double>(u) > .02)
                    continue;
                double depth = edge.at<float>(u) / px;
                double target = view.cover.at<double>(u);
                double shortage = target - cover[v].at<double>(u);
                double priority = view.far.at<double>(u) > 1e4 ? 3.5 : .85;
                weight[id] = priority * step(target, .66, .96) * step(shortage, .08, .76) *
                             step(depth, .015, .16) * step((limit - y) / px, 0., .68) *
                             (1. - step(reach, 1., 1.42));
            }
        double deficit = std::accumulate(weight.begin(), weight.end(), 0.) / (px * px);
        if (deficit < .18)
            continue;
        int n = std::min(top.count() / 3, int(1300 * deficit));
        Bundle trial(k);
        I use(top.count());
        for (int id : rng.sample(weight, n)) {
            int x = std::clamp(int(id % view.w + .33 * px * rng.normal()), 0, view.w - 1);
            int y = std::clamp(int(id / view.w + .30 * px * rng.normal()), 0, view.h - 1);
            int d = nearest[y * view.w + x];
            const auto &pool = options[d];
            int z = pool[rng.integer(0, int(pool.size()))], i = z / k, j = z % k;
            if (use[i] >= 24)
                continue;
            ++use[i];
            bool reflect = mirror(top.p[i * k]);
            V p = pose[v * top.p.size() + z], q = view.at(reflect ? flip(p) : p);
            auto dx = axis(view.cam, 0), dy = axis(view.cam, 1);
            V shift =
                (dx * (id % view.w - q[0] + rng.unit() - .5) + dy * (id / view.w - q[1] + rng.unit() - .5)) *
                (q[2] / view.cam.zoom);
            if (reflect)
                shift = flip(shift);
            const auto *line = top.p.data() + i * k;
            double span = 0;
            for (int l = 1; l <= j; l++)
                span += length(line[l] - line[l - 1]);
            if (length(shift) > .78 * span)
                continue;
            V scatter = unit({rng.normal(), rng.normal(), rng.normal()}) * (rng.unit() * .13);
            for (int l = 0; l < k; l++) {
                double t = double(l) / j;
                V next = line[l] + shift * step(t, 0., 1.) +
                         scatter * (std::sin(pi * std::min(t, 1.)) + step(t, 1., 2.));
                // Bend tips just inside the joint silhouette. Keep the root
                // attached and test the result again after actual pose transfer.
                if (l >= 2)
                    for (int pass = 0; pass < 2; pass++)
                        for (size_t a = 0; a < g.views.size(); a++) {
                            const auto &cam = g.views[a];
                            V sample = pose[a * top.p.size() + i * k + l] + next - line[l];
                            bool mirrored = cam.name == "side" && line[0][0] * cam.cam.at[0] < 0;
                            V uv = cam.at(mirrored ? flip(sample) : sample);
                            double depth = cam.read(border[a], uv, 1.);
                            if (depth >= .08)
                                continue;
                            auto derivative = [&](int axis) {
                                V lo = uv, hi = uv;
                                lo[axis] -= 2;
                                hi[axis] += 2;
                                return cam.read(border[a], hi) - cam.read(border[a], lo);
                            };
                            V normal = axis(cam.cam, 0) * derivative(0) + axis(cam.cam, 1) * derivative(1);
                            V change =
                                unit(normal) * std::min(.45, (.08 - depth) * uv[2] * cam.near / cam.cam.zoom);
                            next = next + (mirrored ? flip(change) : change);
                        }
                trial.p.push_back(next);
            }
            trial.width.push_back(WIDE * (.83 + .40 * rng.unit()));
            trial.tint.push_back(top.tint[i] * std::exp(.16 * rng.normal()));
        }
        auto held = comb.carry(trial.p);
        int prior = added.count();
        for (int i = 0; i < trial.count(); i++) {
            bool valid = true;
            for (size_t a = 0; a < g.views.size() && valid; a++) {
                const auto &camera = g.views[a];
                bool reflect = camera.name == "side" && trial.p[i * k][0] * camera.cam.at[0] < 0;
                for (int j = 1; j < k; j++) {
                    V p = held[a * trial.p.size() + i * k + j];
                    V q = camera.at(reflect ? flip(p) : p);
                    if (q[2] > camera.read(camera.far, q, 1e5) + .04)
                        continue;
                    if (camera.read(border[a], q, -1.) < -.01 || camera.read(comb.openings[a], q) > .02 ||
                        camera.read(camera.empty, q, 1.) > .08) {
                        valid = false;
                        break;
                    }
                }
            }
            if (valid)
                added.append(trial, i, trial.p.data() + i * k);
        }
        std::printf("volume %s %.3f weighted cm2 deficit, supported %d of %d guides\n", view.name.c_str(),
                    deficit, added.count() - prior, trial.count());
    }
    if (added.count())
        out.push_back(std::move(added));
    event(comb.ctx, "hair.layers.volume", start);
}
} // namespace hair

namespace hair {
// Where scalp remains visible under a photographed fringe, grow short
// arched locks over it. Orient each group from the local structure tensor.
void fill_fringe(const Comb &comb, Bundles &bundles, const FibreTraits &traits) {
    auto begin = Clock::now();
    auto &g = comb.g;
    const auto &front = g.views[0], &side = g.views[1];
    std::vector<Mat> projected;
    comb.drawn(bundles, &projected);
    Mat target = front.cover.clone(), support;
    Mat profile = temple_support(side.hair, side.clear, side.cover, comb.openings[1], side.near);
    if (traits.gray_ratio > 0) {
        Mat silver = silver_support(front.colour, front.hair, front.clear, comb.openings[0], front.near);
        cv::max(target, silver, target);
        auto pale = silver_support(side.colour, side.hair, side.clear, comb.openings[1], side.near);
        cv::max(profile, pale, profile);
    }
    // A front curl must not leave an isolated tuft on the visible cheek.
    // The profile needs connected strands, including light tips outside its mask.
    cv::GaussianBlur(profile, profile, {}, .065 * side.near);
    target.setTo(0, (front.clear == 0) | (comb.openings[0] > .02));
    cv::GaussianBlur(target, support, {}, .085 * front.near);
    Mat dist;
    cv::distanceTransform(front.hair == 0, dist, cv::DIST_L2, 5);
    double bottom = crown_limit(g, front) + .65 * front.near;
    D weights(g.p.size());
    for (int i = 0; i < int(weights.size()); ++i) {
        V a = g.held[0].first[i], n = g.held[0].second[i];
        V q = front.at(a);
        cv::Point u(cvRound(q[0]), cvRound(q[1]));
        if (!inside(support, u) || u.y > bottom || dist.at<float>(u) > 1.45 * front.near || n[1] < .28 ||
            g.cover[i] < SOME || front.sees(a, n, .25) < .12)
            continue;
        double goal = support.at<double>(u);
        weights[i] = step(goal, .39, .86) * step(goal - projected[0].at<double>(u), .03, .59);
    }
    double missing = g.area * std::accumulate(weights.begin(), weights.end(), 0.) / weights.size();
    if (missing < .2)
        return;
    Random rng(23);
    constexpr int k = 12;
    Bundle trial(k);
    auto guides = rng.sample(weights, std::min(1800, int(missing * 112)));
    for (int id : guides) {
        V root = g.p[id], normal = g.n[id];
        V q = front.at(g.held[0].first[id]);
        auto dir = tangent(front.grain, {cvRound(q[0]), cvRound(q[1])});
        double sign = root[0] > 0 ? 1. : -1.;
        if (dir.y < 0)
            dir = -dir;
        double dx = std::clamp(dir.x, -.86, .86);
        V along = lay({dx, -.05, -std::max(.34, dir.y)}, normal);
        V across = unit(cross(along, normal));
        double span = .75 + 1.25 * rng.unit();
        double arc = .3 + .65 * rng.unit();
        double wave = .08 * traits.drift() + .13 * rng.unit();
        for (int f = 0; f < 8; ++f) {
            V off = along * (.09 * rng.normal()) + across * (.105 * rng.normal());
            double len = span * (.85 + .27 * rng.unit());
            double height = arc * (.82 + .32 * rng.unit());
            double bend = wave * (.7 + .55 * rng.unit());
            for (int j = 0; j < k; ++j) {
                double t = double(j) / (k - 1);
                V p = root + off + along * (t * len) + normal * (height * std::sin(pi * t * .91) - .008);
                p = p + across * (sign * bend * std::sin(2 * pi * t));
                trial.p.push_back(p);
            }
            trial.width.push_back(WIDE * (.69 + .48 * rng.unit()));
            trial.tint.push_back(g.tone * std::exp(.2 * rng.normal()));
        }
    }
    auto held = comb.carry(trial.p);
    Bundle kept(k);
    D stops;
    for (int i = 0; i < trial.count(); ++i) {
        int last = -1;
        double threshold = .14 + .38 * rng.unit();
        for (int j = 0; j < k; ++j) {
            int z = i * k + j;
            V a = front.at(held[z]), p = held[z + trial.p.size()];
            V b = side.at(p[0] * side.cam.at[0] < 0 ? flip(p) : p);
            if (front.read(support, a) < threshold || front.read(comb.openings[0], a) > .02 ||
                (b[2] < side.read(side.far, b, 1e5) + .04 &&
                 (side.read(profile, b) < threshold || side.read(side.area, b) < .5 ||
                  side.read(comb.openings[1], b) > .02)))
                break;
            last = j;
        }
        if (last < 4)
            continue;
        stops.push_back(last);
        kept.append(trial, i, trial.p.data() + i * k);
    }
    std::printf("fringe %.2f cm2 projected need, %d of %d short fibres supported\n", missing, kept.count(),
                trial.count());
    if (kept.count()) {
        cut(kept, stops);
        bundles.push_back(std::move(kept));
    }
    event(comb.ctx, "hair.layers.fringe", begin);
}
} // namespace hair

namespace hair {
// Use the dense silhouette rather than the highest stray hair. The two
// photographs can disagree in height. Share that residual between views
// with a smooth strain field instead of clipping each tip at the side mask.
void balance_roof(const Comb &comb, Bundles &bundles) {
    auto start = Clock::now();
    const auto &g = comb.g;
    const auto &front = g.views[0], &side = g.views[1];
    std::vector<Mat> coverage;
    comb.drawn(bundles, &coverage);
    auto dense = [&](int i) {
        const auto &v = g.views[i];
        Mat filtered;
        cv::GaussianBlur(coverage[i], filtered, {}, .09 * v.near);
        return roof(filtered > .64, std::clamp(int(crown_limit(g, v)), 0, v.h));
    };
    auto have = dense(0);
    auto target = [&](const Photo &v) {
        return roof(outline(v) & (v.hair != 0), std::clamp(int(crown_limit(g, v)), 0, v.h));
    };
    auto want = target(front), profile = target(side);
    int forelock_u = 0;
    while (forelock_u < side.w && profile[forelock_u] >= side.h)
        ++forelock_u;
    int peak = *std::min_element(want.begin(), want.end());
    Mat lift = Mat::zeros(1, front.w, CV_64F);
    for (int x = 0; x < front.w; x++) {
        if (have[x] >= front.h || want[x] >= front.h)
            continue;
        double delta = (have[x] - want[x] - 1.) / front.near;
        lift.at<double>(0, x) =
            std::clamp(delta, 0., 1.85) * (1. - step((want[x] - peak) / front.near, 1.7, 4.));
    }
    cv::GaussianBlur(lift, lift, {}, .54 * front.near);
    double rise;
    cv::minMaxLoc(lift, nullptr, &rise);
    if (rise < .28)
        return;
    for (auto &b : bundles) {
        if (!b.count())
            continue;
        auto pose = comb.carry(b.p);
        each(
            b.count(),
            [&](int i) {
                int k = b.steps;
                for (int j = 1; j < k; ++j) {
                    size_t z = size_t(i) * k + j;
                    V a = front.at(pose[z]), p = pose[b.p.size() + z];
                    if (p[0] * side.cam.at[0] < 0)
                        p = flip(p);
                    V s = side.at(p);
                    int x = cvRound(a[0]), u = cvRound(s[0]);
                    if (x < 0 || x >= front.w || u < 0 || u >= side.w || profile[u] >= side.h ||
                        have[x] >= front.h)
                        continue;
                    double room = (s[1] - profile[u]) * s[2] / side.cam.zoom;
                    double below = (a[1] - have[x]) / front.near;
                    double request = lift.at<double>(0, x) * (1. - step(below, .15, 3.2));
                    // Keep outlying strands and roots stationary. Lift working
                    // lengths in coherent groups, preserving their original curl,
                    // while rounding the medial dome and protecting the front forelock.
                    double dome = step(double(u - forelock_u) / side.near, 2.3, 5.2);
                    double center = 1. - step(std::abs(a[0] - .5 * front.w) / front.near, 1.3, 4.4);
                    double dome_lift = dome * (.25 + .75 * center);
                    double margin = std::min(.03 + .68 * dome_lift, (.10 + .55 * dome_lift) * request);
                    double dz = std::min(request, margin + .82 * std::max(0., room));
                    dz *= step(room, -.04 - .58 * dome_lift, .12);
                    dz *= step(j, 0., std::max(3., .36 * k)) * step(below, -1.3, -.24);
                    b.p[z][2] += dz;
                }
            },
            128);
    }
    std::printf("dense crown: measured peak %d px, before %d px, requested lift "
                "%.2f cm\n",
                peak, *std::min_element(have.begin(), have.end()), rise);
    event(comb.ctx, "hair.layers.dome", start);
}
} // namespace hair
