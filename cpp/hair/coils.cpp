// Cluster short helices on supported scalp, then colour only the visible layer.
#include "coils.hpp"
#include "layers.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
// Silver tips can be as bright as skin. Keep the measured gaps at the boundary
// while restoring density in the interior of the segmented hair.
void coil_density(const cv::Mat &hair, double near, cv::Mat &strands) {
    require(near > 0 && hair.type() == CV_8U && strands.type() == CV_64F && hair.size() == strands.size(),
            "invalid coil density maps");
    cv::Mat inside;
    cv::distanceTransform(hair, inside, cv::DIST_L2, 5);
    each(
        hair.rows,
        [&](int y) {
            auto row = strands.ptr<double>(y);
            for (int x = 0; x < hair.cols; ++x)
                row[x] = std::max(row[x], .97 * step(inside.ptr<float>(y)[x] / near, .02, .22));
        },
        8);
}

// A neutral thread over dark neighbours is stronger evidence than an
// equally bright patch of skin or a broad highlight on the whole lock.
cv::Mat silver_detail(const cv::Mat &rgb, const cv::Mat &hair, double px) {
    require(rgb.type() == CV_64FC3 && hair.type() == CV_8U && rgb.size() == hair.size() && px >= 2,
            "invalid silver detail frame");
    cv::Mat value(rgb.size(), CV_64F), neutral(rgb.size(), CV_64F), broad, inside;
    cv::distanceTransform(hair != 0, inside, cv::DIST_L2, 5);
    D levels;
    for (int y = 0; y < rgb.rows; ++y)
        for (int x = 0; x < rgb.cols; ++x) {
            auto c = rgb.at<V>(y, x);
            double l = std::sqrt(.21 * c[0] + .72 * c[1] + .07 * c[2]);
            value.at<double>(y, x) = l;
            neutral.at<double>(y, x) = step(std::abs(c[0] - c[2]) / (.015 + c[0] + c[2]), .40, .12);
            if (inside.at<float>(y, x) > .35 * px)
                levels.push_back(l);
        }
    if (levels.size() < px * px)
        return cv::Mat::zeros(rgb.size(), CV_64F);
    double base = percentile(levels, .5), span = std::max(.04, percentile(levels, .90) - base);
    cv::GaussianBlur(value, broad, {}, .15 * px);
    for (int i = 0; i < int(rgb.total()); ++i) {
        double l = value.ptr<double>()[i];
        neutral.ptr<double>()[i] *= step(l - base, .35 * span, 1.75 * span) *
                                  step(l - broad.ptr<double>()[i], .12 * span, 1.05 * span);
    }
    cv::GaussianBlur(neutral, neutral, {}, .11 * px);
    return neutral;
}

// Fine lines in uncovered skin can have the same contrast as a wisp.
// Backing must fade with the packed groom before the UV feedback pass.
void coil_backing(cv::Mat &paint, const cv::Mat &coverage, double px, double eye_row) {
    require(paint.type() == CV_64F && coverage.type() == CV_32F && coverage.size() == paint.size() &&
                px >= 2 && eye_row > 0 && eye_row < paint.rows, "invalid curl backing");
    cv::Mat support, broad;
    cv::GaussianBlur(coverage, support, {}, .18 * px);
    cv::GaussianBlur(paint, broad, {}, .08 * px);
    for (int y = 0; y < eye_row; ++y) {
        double amount = step(eye_row - y, 0., .65 * px);
        for (int x = 0; x < paint.cols; ++x) {
            double occupied = support.at<float>(y, x);
            double &a = paint.at<double>(y, x);
            double limit = step(occupied, .015, .68);
            double smooth = std::lerp(broad.at<double>(y, x), a, step(occupied, .35, .85));
            a = std::lerp(a, std::min({a, smooth, limit}), amount);
        }
    }
}

// Compare local colour and fine structure to the same photo's dense
// curls and bare skin. Bright forehead reflections also have low chroma.
cv::Mat coil_transition(const cv::Mat &rgb, const cv::Mat &hair, const cv::Mat &skin, double px,
                        cv::Mat &openings) {
    require(rgb.type() == CV_64FC3 && hair.type() == CV_8U && skin.type() == CV_8U &&
                openings.type() == CV_64F && rgb.size() == hair.size() && hair.size() == skin.size() &&
                hair.size() == openings.size() && px >= 2, "invalid coil transition maps");
    cv::Mat light(rgb.size(), CV_64F), warm(rgb.size(), CV_64F), low, detail;
    D curls, face;
    for (int y = 0; y < rgb.rows; ++y)
        for (int x = 0; x < rgb.cols; ++x) {
            V c = rgb.at<V>(y, x);
            double tone = (c[0] - c[2]) / (.01 + c[0] + c[2]);
            light.at<double>(y, x) = std::log(.02 + .21 * c[0] + .72 * c[1] + .07 * c[2]);
            warm.at<double>(y, x) = tone;
            if (hair.at<uchar>(y, x))
                curls.push_back(tone);
            else if (skin.at<uchar>(y, x))
                face.push_back(tone);
        }
    if (curls.size() < px * px || face.size() < px * px)
        return {};
    double base = percentile(curls), span = percentile(face, .75) - base;
    if (span < .12)
        return {};
    cv::GaussianBlur(light, low, {}, .10 * px);
    cv::GaussianBlur(cv::abs(light - low), detail, {}, .15 * px);
    cv::GaussianBlur(warm, warm, {}, .16 * px);
    D texture;
    for (size_t i = 0; i < hair.total(); ++i)
        if (hair.at<uchar>(int(i)))
            texture.push_back(detail.ptr<double>()[i]);
    double scale = std::max(.08, percentile(texture));
    for (size_t i = 0; i < hair.total(); ++i) {
        double t = detail.ptr<double>()[i] / scale;
        double redness = (warm.ptr<double>()[i] - base) / span;
        // A true part exposes smooth skin. Flecks within a textured lock
        // should not erase every curl crossing the fleck in either view.
        if (hair.at<uchar>(int(i)) && t > .48 && redness < .42)
            openings.at<double>(int(i)) = 0;
        warm.ptr<double>()[i] = step(redness, .51, .28) * step(t, .70, 1.05);
    }
    return warm;
}

namespace {
D support(Comb &comb, bool grey) {
    auto &g = comb.g;
    D weight(g.p.size()), observed(g.p.size()), silver(g.p.size());
    for (size_t v = 0; v < g.views.size(); ++v) {
        auto &view = g.views[v];
        auto &target = comb.rest.at(v);
        coil_density(view.hair, view.near, target);
        // Segmenters often class mixed silver temple curls as skin. Restore
        // only neutral, textured evidence connected to existing hair. Measure
        // before the parting veto so silver highlights mistaken for skin can
        // be recovered. Weak evidence cannot override a photographed gap.
        cv::Mat pale, edge = coil_transition(view.colour, view.hair, (view.area == 1) & view.clear,
                                             view.near, comb.openings[v]);
        if constexpr (LL_PHOTO_HAIRLINE)
            if (grey && view.name == "side") {
                pale = silver_support(view.colour, view.hair, view.clear,
                                      cv::Mat::zeros(view.clear.size(), CV_64F), view.near);
                cv::morphologyEx(pale, pale, cv::MORPH_CLOSE, round_(.16, view.near));
                cv::GaussianBlur(pale, pale, {}, .09 * view.near);
                if (!edge.empty()) {
                    cv::Mat disputed = (view.hair == 0) & (view.clear != 0) & (view.area == 1);
                    cv::Mat reach;
                    cv::distanceTransform(view.hair == 0, reach, cv::DIST_L2, 5);
                    cv::Mat near;
                    reach.convertTo(near, CV_64F, -1. / (2.8 * view.near), 1.);
                    cv::Mat donor = cv::min(1.8 * pale, 1.);
                    cv::max(donor, near, donor);
                    cv::Mat support = edge.mul(donor);
                    // Bridge short breaks between supported curls. Keep the outer
                    // contour and protect occluding ears and smooth bare skin.
                    cv::Mat closed;
                    cv::morphologyEx(support, closed, cv::MORPH_CLOSE, round_(.54, view.near));
                    closed *= .72;
                    cv::max(support, closed, support);
                    support.copyTo(pale, disputed);
                    cv::Mat bare;
                    cv::distanceTransform(disputed & (support < .07), bare, cv::DIST_L2, 5);
                    view.empty.setTo(.2, bare > .09 * view.near);
                }
                comb.openings[v].setTo(0., (view.clear != 0) & (pale > .27));
                pale.setTo(0., (view.clear == 0) | (comb.openings[v] > .02));
                view.empty.setTo(0., pale > .14);
            }
        cv::Mat distance;
        cv::distanceTransform(view.hair == 0, distance, cv::DIST_L2, 5);
        distance.convertTo(distance, CV_64F, 1 / view.near);
        auto observe = [&](const auto &samples) {
            each(
                g.p.size(),
                [&](int i) {
                    V p = samples.first[i], q = view.at(p);
                    double trust = view.sees(p, samples.second[i]) * view.read(view.clear, q);
                    if (!pale.empty() && std::abs(g.n[i][0]) > .5)
                        silver[i] = std::max(silver[i], trust * view.read(pale, q));
                    double soft = view.read(view.cover, q) * step(view.read(distance, q, 1e5), .85, .15);
                    weight[i] += trust * std::max(view.read(target, q), soft);
                    observed[i] += trust;
                },
                128);
        };
        observe(g.held[v]);
        if (view.name == "side")
            observe(g.twin(v));
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        double known = std::min(1., 2 * observed[i]);
        double share = known * weight[i] / std::max(1e-6, observed[i]) + (1 - known) * g.cover[i];
        weight[i] = step(share, .24, .87) * step(g.cover[i], .16, .56);
        weight[i] = std::max(weight[i], step(silver[i], .06, .47));
    }
    return weight;
}
} // namespace

void Coils::sample(const Points &p, const D &edge, const D &support, double area) {
    require(p.size() == edge.size() && p.size() == support.size() && area > 0 && diameter > 0,
            "invalid short coil scalp");
    Points dense;
    for (size_t i = 0; i < p.size(); ++i)
        if (support[i] > .75)
            dense.push_back(p[i]);
    require(!dense.empty(), "no supported scalp for short coils");
    Tree tree(dense);
    D density(p.size());
    each(
        p.size(),
        [&](int i) {
            // Isolated colour far from any dense patch cannot seed a coil.
            double distance = tree.query<1>(p[i]).d[0];
            density[i] = support[i] * step(distance, .6, .14) * (1 + .55 * step(edge[i], .9, .1));
        },
        128);
    double mean = std::accumulate(density.begin(), density.end(), 0.) / density.size();
    int count = int(std::clamp(std::nearbyint(area * mean / diameter), 1., 60000.));
    roots = Random(73).sample(density, count);
    strength.resize(count);
    for (int i = 0; i < count; ++i)
        strength[i] = support[roots[i]];
}

std::optional<Coils> prepare_coils(Comb &comb, const Stand &stand, const FibreTraits &traits) {
    const auto &g = comb.g;
    if (!g.photo_hairline || g.knot || traits.pattern != "coily")
        return std::nullopt;
    auto start = Clock::now();
    Coils coils{traits, traits.on_head(stand.scale)};
    coils.sample(g.p, g.edge, support(comb, traits.gray_ratio > 0), g.area);
    event(comb.ctx, "hair.coils.sample", start);
    return coils;
}

Bundle Coils::springs(const std::vector<Site> &sites, V tone, Random &rng) const {
    int n = sites.size(), locks = std::max(1, n / 21);
    require(n > 0 && n == strength.size(), "invalid coil sites");
    I guides = rng.choice(n, locks);
    Points feet;
    for (int i : guides)
        feet.push_back(sites[i].foot);
    Tree tree(feet);

    // Draw all variation before parallel growth. A change to the fitted height
    // must not change a tuft's phase, handedness or membership on the next turn.
    D tilt = rng.uniform(locks, -1.3, 1.3);
    D height = rng.uniform(locks, .77, 1.06), lift = rng.normal(n);
    D radius = rng.uniform(locks, .175, .31), spread = rng.uniform(n, .79, 1.17);
    D release = rng.uniform(n);
    D turns = rng.uniform(locks, 1.95, 2.55), winding = rng.normal(n);
    D phase = rng.uniform(locks, -pi, pi), offset = rng.normal(n);
    D hand = rng.uniform(locks, -1, 1), lean = rng.uniform(locks, .55, 1.5);
    D width = rng.uniform(n, .76, 1.24);
    D shade = rng.normal(locks), tint = rng.normal(n);
    Bundle top(19, n);
    each(
        n,
        [&](int i) {
            auto &site = sites[i];
            auto nearest = tree.query<1>(site.foot);
            int k = nearest.ids[0];
            V normal = site.normal, along = lay(sites[guides[k]].flow, normal);
            if (length(along) < .5)
                along = lay(std::abs(normal[2]) < .9 ? V{0, 0, 1} : V{1, 0, 0}, normal);
            V axis = along * std::cos(tilt[k]) + cross(normal, along) * std::sin(tilt[k]);
            V side = cross(normal, axis);
            double fringe = step(site.edge, 0, .9) * strength[i];
            double thickness = std::max(site.coat, .09 + .26 * strength[i]);
            double high = thickness * std::clamp(height[k] + .12 * lift[i], .38, 1.22);
            double wide = radius[k] * (.54 + .46 * fringe) * spread[i];
            double cycles = (turns[k] + .075 * winding[i]) * (.74 + .26 * fringe);
            double sweep = std::min(.54, .48 * high) * lean[k];
            V shift = feet[k] - site.foot;
            V drift = (shift - normal * dot(shift, normal)) * (.69 * step(nearest.d[0], .54, .24) * fringe);
            for (int j = 0; j < top.steps; ++j) {
                double t = double(j) / (top.steps - 1), join = step(t, 0, .27);
                double loose = release[i] < .12 ? step(t, .59, 1.) : 0;
                double angle = phase[k] + offset[i] * (1.1 - .79 * join + loose) +
                               2 * pi * std::copysign(cycles, hand[k]) * t;
                double ring = wide * step(t, 0, .15) * (1 + .25 * loose);
                double rise = high * std::pow(t, .76);
                rise += std::min(.48 * ring, .45 * rise) * std::sin(angle) + .09 * loose;
                top.p[i * top.steps + j] =
                    site.foot + normal * (j ? rise : -.04) + drift * (join * (1 - .38 * loose)) +
                    axis * (sweep * t + .84 * ring * std::sin(angle)) + side * (ring * std::cos(angle));
            }
            top.width[i] = diameter * width[i] * (.6 + .4 * fringe);
            top.tint[i] = tone * std::exp(.25 * shade[k] + .35 * tint[i]);
        },
        128);
    return top;
}

Bundles Coils::layers(const Bundle &top, const std::vector<Site> &sites, const B &keep, V tone) const {
    require(top.steps >= 8 && keep.size() == top.count() && sites.size() == keep.size() &&
                strength.size() == keep.size(),
            "invalid short coil layers");
    Bundles result;
    result.emplace_back(top.steps);
    result.emplace_back(8);
    I core;
    for (int i = 0; i < top.count(); ++i)
        if (keep[i]) {
            result[0].append(top, i, top.p.data() + i * top.steps);
            if ((strength[i] > .78 && sites[i].edge > .15) || strength[i] > .82)
                core.push_back(i);
        }
    require(result[0].count(), "no coils clear the photographed skin");
    if (!core.empty()) {
        auto &under = result[1];
        // A wider copy of the tuft's first turn leaves the same exposed scalp
        // between guides. Wind a low, independently phased curl at each sampled
        // foot, staying inside the supported margin and below the outer layer.
        Random rng(97);
        for (int k : rng.choice(core.size(), std::min<int>(29000, core.size()))) {
            int i = core[k];
            const auto &s = sites[i];
            V a = lay(std::abs(s.normal[2]) < .9 ? V{0, 0, 1} : V{1, 0, 0}, s.normal);
            V b = cross(s.normal, a);
            double phase = rng.unit() * 2 * pi, winding = rng.unit() < .5 ? -1 : 1;
            double height = std::clamp(.32 * s.coat, .12, .26);
            // The root starts 0.04 cm below the surface. Keep the full arc
            // inside the supported 4.5 mm neighbourhood, including its rise.
            double limit = std::sqrt(.449 * .449 - square(height + .04));
            double r = std::min(limit, (.18 + .20 * rng.unit()) * strength[i]);
            under.p.push_back(top.p[i * top.steps]);
            for (int j = 1; j < under.steps; ++j) {
                double t = double(j) / (under.steps - 1);
                double angle = phase + winding * 2 * pi * t;
                V radial = a * std::sin(angle) + b * std::cos(angle);
                under.p.push_back(s.foot + s.normal * (height * std::sqrt(t)) +
                                  radial * (r * step(t, 0, .32)));
            }
            under.width.push_back(.05 * strength[i] * (.66 + .34 * step(s.edge, .10, .60)));
            under.tint.push_back(tone * .7);
        }
    }
    return result;
}

namespace {
B silver(const Bundle &b, const FibreTraits &traits, const std::array<Points, 2> &ears, Random &rng) {
    int n = b.count(), count = int(std::nearbyint(n * traits.gray_ratio));
    require(count >= 0 && count <= n, "invalid silver count");
    B white(n);
    if (!count)
        return white;
    auto root = [&](int i) { return b.p[i * b.steps]; };
    I order(n);
    std::iota(order.begin(), order.end(), 0);
    if (traits.gray_distribution == "uniform") {
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
            V a = root(i), b = root(j);
            return std::tie(a[2], a[1], a[0]) < std::tie(b[2], b[1], b[0]);
        });
        for (int j = 0; j < count; ++j)
            white[order[int((j + .5) * n / count)]] = 1;
        return white;
    }
    D rank(n);
    for (auto &r : rank)
        r = -std::log(-std::log1p(-rng.unit()));
    if (traits.gray_distribution == "temples") {
        D distance(n, INFINITY);
        for (auto &ear : ears) {
            require(!ear.empty(), "missing temple landmarks");
            V center{};
            double low = INFINITY, high = -INFINITY;
            for (V p : ear) {
                center = center + p;
                low = std::min(low, p[2]);
                high = std::max(high, p[2]);
            }
            double h = high - low;
            require(h > 0, "invalid ear height");
            center = center / ear.size() + V{0, .45, .65} * h;
            for (int i = 0; i < n; ++i)
                distance[i] = std::min(distance[i], length(root(i) - center) / h);
        }
        // Coils do not travel far from their roots. Use a broader falloff
        // than long flowing hairs to avoid solid white temple patches.
        for (int i = 0; i < n; ++i)
            rank[i] -= .5 * square(distance[i]);
    }
    std::nth_element(order.begin(), order.begin() + count, order.end(),
                     [&](int i, int j) { return rank[i] == rank[j] ? i < j : rank[i] > rank[j]; });
    for (int j = 0; j < count; ++j)
        white[order[j]] = 1;
    return white;
}
} // namespace

void Coils::finish_geometry(Bundles &layers) const {
    require(layers.size() == 2, "missing short coil layers");
    auto &top = layers[0];
    if (traits.diameter_um > 0) {
        // Three-sided tubes are specified by their circumdiameter. The
        // measured width is their mean projection over viewing angles.
        double projected = 3 * std::sin(pi / 3) / pi;
        for (auto &width : top.width)
            width /= projected;
    }
    // Select silver on the retained curves after wearer clearance.
    // Each backing tube represents several occluded fine fibres. Broadening
    // their lobe prevents a single polished highlight between the upper curls.
    layers[1].roughness.assign(layers[1].count(), .55);
}

void finish_fibre_colour(Bundle &top, const FibreTraits &traits, const std::array<Points, 2> &ears) {
    if (!top.count() || (!traits.gray_ratio && traits.ellipticity <= 1.5))
        return;
    Random rng(29);
    B white = silver(top, traits, ears, rng);
    double floor = traits.ellipticity > 1.5 ? .32 + .08 * (traits.ellipticity - 1.5) : 0;
    top.roughness.assign(top.count(), floor);
    for (int i = 0; i < top.count(); ++i)
        if (white[i]) {
            top.tint[i].fill(.55 + .25 * rng.unit());
            top.roughness[i] = std::max(floor, traits.white_roughness);
        }
}
} // namespace hair
