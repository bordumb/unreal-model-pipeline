// Fit the visible lower hairline after additive fills, before packed collision
// repair.
#include "photos/lower.hpp"
#include "comb.hpp"
#include "photos/sweep.hpp"

#include <opencv2/imgproc.hpp>
namespace hair {
void sweep_report(const cv::Mat &, const cv::Mat &, const cv::Mat &, const Path &);
void lower_report(const Photo &, const cv::Mat &, const cv::Mat &, const cv::Mat &, int, int, const Path &);

// Fill short unsupported runs at the ear from eligible scalp roots. Only
// the projected length that lies over missing photographed hair earns a vote.
static void rim_fibres(Comb &comb, Bundles &all, const cv::Mat &visible, const cv::Mat &hidden) {
    const auto &g = comb.g;
    const auto &side = g.views[1], &front = g.views[0];
    auto start = Clock::now();
    const auto size = hidden.size();
    cv::Mat band = cv::Mat::zeros(size, CV_8U);
    std::vector<cv::Point> patch;
    for (const auto &ear : g.ears)
        for (auto p : ear)
            if (p[0] * side.cam.at[0] > 0) {
                V q = side.at(p);
                patch.emplace_back(cvRound(q[0]), cvRound(q[1]));
            }
    if (patch.size() < 3 || comb.openings.size() < 2)
        return;
    require(comb.openings[1].type() == CV_64F, "expected projected openings");
    std::vector<cv::Point> hull;
    cv::convexHull(patch, hull);
    cv::fillConvexPoly(band, hull, cv::Scalar(255));
    cv::Mat rim;
    cv::dilate(band, rim, round_(.95, side.near));
    cv::Mat support;
    cv::dilate(side.hair, support, round_(.23, side.near));
    support = side.hair | (support & rim & (side.area == 1) & (side.cover > .33));
    const bool tied = g.knot.has_value();
    cv::Mat cover = side.cover, zones;
    if (tied) {
        // A soft edge can be labelled skin. Only extend from adjacent dense
        // hair into the measured transition, outside the ear and real partings.
        NSDictionary *view = skin::photos(comb.ctx.home)[@"side"];
        const int forward = side.cam.at[0] < 0 ? 1 : -1;
        NSArray *places = view[@"places"][forward > 0 ? @"ear_r" : @"ear_l"][@"at"];
        std::vector<cv::Point> measured;
        for (NSArray *p in places) {
            require([p isKindOfClass:NSArray.class] && p.count == 2, "bad profile ear measurement");
            double x = [p[0] doubleValue], y = [p[1] doubleValue];
            if (!(x >= 0 && x < side.w && y >= 0 && y < side.h))
                return;
            measured.emplace_back(cvRound(x), cvRound(y));
        }
        auto source = skin::image(skin::input_path(comb.ctx.home, view[@"photo"]), side.w, side.h);
        auto field = photo::ear_sweep(cv::Mat(size, CV_8UC3, source.data()), measured, forward);
        if (field.alpha.empty())
            return;
        cv::Mat nearby;
        cv::dilate(side.hair, nearby, round_(1.32, side.near));
        support =
            nearby & (field.alpha > .10) & ((side.area == 1) | (side.area == 2)) & (comb.openings[1] <= .02);
        cv::dilate(band, band, round_(2., side.near));
        band &= (field.band != 0);
        cover = field.alpha;
        zones = field.band;
    } else
        cv::dilate(band, band, round_(3.25, side.near));
    cv::Mat want = cv::Mat::zeros(size, CV_64F);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x) {
            if (!band.at<uchar>(y, x) || !support.at<uchar>(y, x) || side.far.at<double>(y, x) >= 1e4 ||
                comb.openings[1].at<double>(y, x) > .02)
                continue;
            if (tied) {
                want.at<double>(y, x) = (zones.at<uchar>(y, x) == 2 ? 1.29 : .69) * cover.at<double>(y, x);
                continue;
            }
            double skin = visible.at<double>(y, x);
            double confidence = step(side.cover.at<double>(y, x), .26, .82);
            want.at<double>(y, x) =
                (rim.at<uchar>(y, x) ? 1.37 : .58) * confidence * std::lerp(.86, .28, step(skin, .17, .69));
        }
    cv::GaussianBlur(want, want, {}, .055 * side.near);
    auto missing = cv::Mat(want - hidden);
    if (cv::countNonZero(missing > .13) < .08 * side.near * side.near)
        return;
    cv::Mat reach;
    cv::dilate(missing, reach, round_(1.24, side.near));
    const auto box = cv::boundingRect(patch);
    const double center = box.x + .5 * box.width;
    Random rng(137);
    constexpr int k = 10;
    Bundle candidates(k);
    for (size_t i = 0; i < g.p.size(); ++i) {
        if (g.cover[i] <= SOME || std::abs(g.n[i][0]) < .42)
            continue;
        bool mirror = g.p[i][0] * side.cam.at[0] < 0;
        auto reflect = [&](V p) { return mirror ? flip(p) : p; };
        V root = reflect(g.held[1].first[i]), n = reflect(g.held[1].second[i]), q = side.at(root);
        if (side.read(reach, q) < .13 || side.sees(root, n, .18) < .16 || !side.read(side.hair, q))
            continue;
        // Pull the hair back toward the tie, rising at the temple and
        // falling behind the helix. Follow local photograph tangents.
        V plan =
            tied ? lay(V{0, -1, .36 * std::tanh((q[0] - center) * (side.cam.at[0] < 0 ? 1 : -1) / side.near)},
                       n)
                 : lay({0, -.42, -1}, n);
        auto [guide, strength] = side.along(root, n, plan);
        V flow = unit(plan + guide * (4.5 * step(strength, .08, .6)));
        // Trace a small fan around the observed axis, curving back toward
        // the tangent as fibres settle. Keep neighbouring tips staggered.
        double scatter = std::clamp(g.tree.query<6>(g.p[i]).d.back() * .6, .04, .18);
        // Wisps near the edge settle out of the tie. Trace those from the
        // dense side too, so the final tips can reach a rootless transition.
        bool ahead = (q[0] - center) * (side.cam.at[0] < 0 ? 1 : -1) > 0;
        const V loose = tied ? lay(V{0, ahead ? 1. : -.18, ahead ? -.81 : -1.}, n) : V{};
        for (int t = 0; t < (tied ? 72 : 36); ++t) {
            double fan = (((t % 36) / 2) + rng.unit()) / 18. * (t % 2 ? 1 : -1);
            double angle = fan * (tied ? .44 : (.21 + .26 * fan * fan));
            bool freed = tied && t % 4 < 2;
            V axis = freed ? loose : flow;
            V dir = reflect(axis * std::cos(angle) + cross(n, axis) * std::sin(angle));
            V offset =
                lay({rng.normal(), rng.normal(), rng.normal()}, g.n[i]) * (scatter * std::sqrt(rng.unit()));
            auto [base, normal, id] = g.near(g.p[i] + offset);
            V tangent = lay(dir, normal);
            double len = .61 + .93 * rng.unit(), lift = .037 + .052 * rng.unit();
            if (tied) {
                len *= 1.9;
                lift *= 1.8;
            }
            V bend = cross(normal, tangent) * (.016 * len * rng.normal());
            for (int j = 0; j < k; ++j) {
                double u = double(j) / (k - 1);
                // Temple tips turn along the hairline as they settle. Vary
                // the bend across the fan so the last row isn't a straight cut.
                double bow = freed ? (ahead ? -.17 - .06 * fan : .035) : .075;
                V arc = tied ? lay(V{0, 0, 1}, normal) * (bow * len * std::sin(pi * u)) : V{};
                candidates.p.push_back(base + tangent * (u * len) + arc + bend * std::sin(pi * u) +
                                       normal * (lift * std::sin(2.45 * u) - .002));
            }
            candidates.width.push_back(WIDE * (.42 + .36 * rng.unit()));
            candidates.tint.push_back(g.tone * std::exp(.22 * rng.normal()));
        }
    }
    if (!candidates.count())
        return;
    auto poses = comb.carry(candidates.p);
    Bundle kept(k);
    cv::Mat budget[2] = {missing.clone(), missing.clone()};
    D stops;
    for (int i = 0; i < candidates.count(); ++i) {
        auto p = poses.data() + i * k;
        auto sidePose = p + candidates.p.size();
        bool mirror = sidePose[0][0] * side.cam.at[0] < 0;
        auto &left = budget[mirror];
        std::array<V, k> path;
        int last = -1;
        double score = 0;
        for (int j = 0; j < k; ++j) {
            V q = side.at(mirror ? flip(sidePose[j]) : sidePose[j]), f = front.at(p[j]);
            double z = side.read(side.far, q, 1e5);
            if (z >= 1e4 || q[2] > z + .10 || z - q[2] > .52 || !side.read(support, q) ||
                side.read(cover, q) < (tied ? .10 : .32) ||
                (f[2] < front.read(front.far, f, 1e5) + .03 && front.read(front.empty, f, 1.) > .10 &&
                 (!tied || front.read(front.clear, f) > .5)))
                break;
            path[j] = q;
            last = j;
            score += std::clamp(side.read(left, q), -.016, .6);
        }
        if (last < 2 || score < .29)
            continue;
        kept.append(candidates, i, candidates.p.data() + i * k);
        stops.push_back(last);
        for (int j = 1; j <= last; j++) {
            auto q = path[j], d = q - path[j - 1];
            int x = cvRound(q[0]), y = cvRound(q[1]);
            double debit = std::hypot(d[0], d[1]) * side.near * candidates.width[i] * (1 - .58 * j / last);
            int r = std::max(1, cvRound(.075 * side.near));
            auto box = cv::Rect(x - r, y - r, 2 * r + 1, 2 * r + 1) & cv::Rect(0, 0, side.w, side.h);
            if (box.area())
                left(box) -= debit / box.area();
        }
    }
    if (tied && kept.count()) {
        if (const char *dir = std::getenv("LIKENESS_TRACE"); dir && *dir) {
            sweep_report(want, missing, budget[0], Path(dir) / "diagnostics" / "hair");
        }
    }
    std::printf("ear %s: %d of %d candidate paths supported\n", tied ? "sweep" : "taper", kept.count(),
                candidates.count());
    if (kept.count()) {
        cut(kept, stops);
        all.push_back(std::move(kept));
    }
    event(comb.ctx, tied ? "hair.sweep.rim" : "hair.taper.rim", start);
}

void lower_hairline(Comb &comb, Bundles &all) {
    auto &g = comb.g;
    if (g.views.size() != 2)
        return;
    if (g.knot) {
        std::vector<cv::Mat> before;
        comb.drawn(all, &before);
        rim_fibres(comb, all, {}, before[1]);
        return;
    }
    auto start = Clock::now();
    auto &v = g.views[1];
    auto visible = photo::lower_scalp(comb.ctx, g, v);
    int support = cv::countNonZero(photo::lower_mask(visible));
    if (!photo::lower_supported(support, v.near))
        return;
    std::vector<cv::Mat> before;
    comb.drawn(all, &before);
    cv::Mat fade = visible.clone();
    for (int i = 0; i < v.w * v.h; ++i) {
        double f = visible.ptr<double>()[i];
        // Scale down the trim where the projected strands barely overlap.
        double overlap = step(before[1].ptr<double>()[i], .18, .73);
        fade.ptr<double>()[i] = step(f, .04, .43) * (.36 + .64 * overlap);
    }
    cv::GaussianBlur(fade, fade, {}, .065 * v.near);
    // A local dark line guides neighbours even when they fall on opposite sides
    // of a grid boundary. Remove broad shading before locating the ridge.
    cv::Mat light;
    cv::extractChannel(v.colour, light, 1);
    cv::log(light + .005, light);
    auto ridge = cv::Mat(smooth(light, .125 * v.near) - smooth(light, .025 * v.near));
    int affected = 0, guided = 0;
    for (auto &b : all) {
        if (!b.count())
            continue;
        auto posed = comb.carry(b.p);
        int k = b.steps;
        for (int i = 0; i < b.count(); i++) {
            V *line = b.p.data() + i * k;
            const V *pose = posed.data() + b.p.size() + i * k;
            bool mirror = pose[0][0] * v.cam.at[0] < 0;
            auto projected = [&](V p) { return v.at(mirror ? flip(p) : p); };
            V q = projected(pose[0]);
            double far = v.read(v.far, q, 1e5);
            if (far >= 1e4 || q[2] > far + .18 || far - q[2] > 1.2)
                continue;
            double amount = v.read(fade, q);
            if (amount < .025)
                continue;
            double span = 0, supportSum = amount;
            for (int j = 1; j < k; j++) {
                V p = projected(pose[j]);
                double z = v.read(v.far, p, 1e5);
                if (z >= 1e4 || v.read(v.area, p) < .5) {
                    amount = 0;
                    break;
                }
                supportSum += v.read(fade, p);
                span += length(line[j] - line[j - 1]);
            }
            if (amount <= 0 || span < .05)
                continue;
            // Preserve long overhanging locks whose roots alone are in the band.
            amount = (.45 * amount + .55 * supportSum / k) * (1 - step(span, 3., 5.));
            if (amount < .025)
                continue;
            auto pixel = cv::Point(cvRound(q[0]), cvRound(q[1]));
            if (!cv::Rect(0, 0, v.w, v.h).contains(pixel))
                continue;
            auto flow = v.grain.at<cv::Vec2d>(pixel);
            double trust = step(std::hypot(flow[0], flow[1]), .13, .62);
            double angle = .5 * std::atan2(flow[1], flow[0]);
            V normal{-std::sin(angle), std::cos(angle), 0};
            V crossFlow = axis(v.cam, 0) * normal[0] + axis(v.cam, 1) * normal[1];
            if (mirror)
                crossFlow = flip(crossFlow);
            // Pull toward a nearby lock, never toward an unobserved edge.
            double best = v.read(ridge, q), pull = 0;
            for (int r = -4; r <= 4; ++r) {
                double offset = r * .025;
                V probe = q + normal * (offset * v.near);
                if (v.read(v.hair, probe) == 0 || v.read(fade, probe) < .025)
                    continue;
                double value = v.read(ridge, probe) - .009 * r * r;
                if (value > best) {
                    best = value;
                    pull = offset;
                }
            }
            V n = std::get<1>(g.near(line[0]));
            V tangent = unit(cross(n, crossFlow));
            crossFlow = unit(crossFlow - n * dot(n, crossFlow));
            V plan = line[k - 1] - line[0];
            if (dot(tangent, plan) < 0)
                tangent = tangent * (-1.);
            double steer = trust * amount * step(length(plan), .08, .35);
            guided += steer > .2;
            double keep = .32 + .53 * trust;
            double target = std::lerp(span, std::min(span * keep, .38 + .76 * trust), amount);
            // Thin individual shafts gradually before shortening another lock.
            // Highly exposed scalp with overlap calls for a finer fibre, not
            // a common clipping plane across all the strands in a group.
            double open = step(v.read(visible, q), .12, .58);
            double thick = step(v.read(before[1], q), .35, .9);
            b.width[i] *= 1. - .35 * steer - .24 * open * thick;
            pull *= 1. - .61 * open;
            V original[34];
            require(k >= 2 && k <= 34, "invalid fade curve count");
            std::copy_n(line, k, original);
            double travelled = 0;
            int m = 1;
            for (int j = 1; j < k; j++) {
                double t = double(j) / (k - 1), goal = t * target;
                while (m < k - 1 && travelled + length(original[m] - original[m - 1]) < goal) {
                    travelled += length(original[m] - original[m - 1]);
                    ++m;
                }
                V segment = original[m] - original[m - 1];
                V diff = original[m - 1] +
                         segment * std::clamp((goal - travelled) / std::max(1e-9, length(segment)), 0., 1.) -
                         line[0];
                // Preserve depth and curvature. Change only the direction in
                // the local scalp plane, keeping the root attached.
                V plane = diff - n * dot(diff, n);
                V aligned = tangent * length(plane) + crossFlow * (pull * step(t, 0., .65));
                line[j] = line[0] + diff + (aligned - plane) * (.86 * steer);
            }
            ++affected;
        }
    }
    std::vector<cv::Mat> after;
    comb.drawn(all, &after);
    auto count = all.size();
    rim_fibres(comb, all, visible, after[1]);
    if (const char *root = std::getenv("LIKENESS_TRACE"); root && *root) {
        if (count != all.size()) {
            after.clear();
            comb.drawn(all, &after);
        }
        lower_report(v, visible, before[1], after[1], affected, guided, Path(root) / "diagnostics" / "hair");
    }
    std::printf("taper: %d supported pixels, %d strands with %d guided\n", support, affected, guided);
    event(comb.ctx, "hair.taper", start);
}
} // namespace hair
