// Thin actual scattered fibers in visible photographed gaps and resample the selected curves.
#include "comb_audit.hpp"
#include "comb.hpp"
#include "photos/fringe.hpp"
#include "look/feedback.hpp"
#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace hair {
void Comb::split() {
    auto start = Clock::now();
    require(clearance && rest.empty(), "invalid graft setup");
    for (const Photo &view : g.views) {
        auto masks = photo::split(ctx, view, g.tone);
        Audit::masks(view, masks.paint, masks.cover, g.tone);
        rest.push_back(std::move(masks.strands));
        openings.push_back(std::move(masks.openings));
    }
    event(ctx, "hair.graft", start);
}
namespace {
bool visible_keep(const Photo &view, const cv::Mat &sheet, const V *line, int steps, bool mirror,
                  double threshold) {
    for (int j = 0; j < steps; j++) {
        auto p = view.at(mirror ? flip(line[j]) : line[j]);
        double depth = view.read(view.far, p, 1e5);
        if (depth < 1e4 && p[2] < depth + .1 && view.read(view.clear, p) > .5 &&
            threshold >= view.read(sheet, p) / .97)
            return false;
    }
    return true;
}
#ifdef LL_METAL
// Each Metal classification is conservative. Recompute unresolved decisions
// exactly in double precision before touching the retained strand indices.
B classify(feedback::Engine &engine, const Photo &view, const cv::Mat &sheet, const V *p, int steps,
           bool mirror, const D &draw) {
    auto start = Clock::now();
    int count = draw.size();
    feedback::Engine::Batch batch(engine);
    auto input = batch.buffer(sizeof(feedback::Q) * count * steps, true);
    auto maps = batch.buffer(sizeof(feedback::Q) * view.w * view.h, true);
    auto answer = batch.buffer(count, true);
    auto dst = static_cast<feedback::Q *>(input.contents);
    each(
        count,
        [&](int i) {
            for (int j = 0; j < steps; j++) {
                int id = i * steps + j;
                V q = view.at(mirror ? flip(p[id]) : p[id]);
                dst[id] = {float(q[0]), float(q[1]), float(q[2]), float(draw[i])};
            }
        },
        128);
    auto map = static_cast<feedback::Q *>(maps.contents);
    each(
        view.h,
        [&](int row) {
            auto far = view.far.ptr<double>(row);
            auto clear = view.clear.ptr<unsigned char>(row);
            auto cover = sheet.ptr<double>(row);
            for (int j = 0; j < view.w; j++)
                map[row * view.w + j] = {float(far[j]), float(clear[j]), float(cover[j]), 0};
        },
        8);
    batch.timing.upload_bytes += input.length + maps.length;
    int dim[] = {view.w, view.h, steps};
    batch.bind(dim, 3, 3);
    batch.run(@"fb_feather", count, {input, maps, answer});
    auto timing = batch.finish(count);
    B out(count);
    std::memcpy(out.data(), answer.contents, count);
    event(engine.ctx, "hair.feather.visibility", start, timing);
    return out;
}
#endif
} // namespace
void Comb::feather(Bundle &b, Random &rng, int layer, int turn) const {
    auto start = Clock::now();
    int n = b.count(), k = b.steps;
    if (!n)
        return;
    require(rest.size() == g.views.size() && b.width.size() == n && b.tint.size() == n,
            "inconsistent feather input");
    auto posed = carry(b.p);
    auto draw = rng.uniform(n);
    B keep(n, 1);
    int rechecks = 0;
    feedback::Engine engine(ctx);
    for (size_t v = 0; v < g.views.size(); v++) {
        const auto &photo = g.views[v];
        auto p = posed.data() + v * b.p.size();
        for (int mirror = 0; mirror <= (photo.name == "side"); mirror++) {
            B flags;
#ifdef LL_METAL
            if (ctx.device) {
                flags = classify(engine, photo, rest[v], p, k, mirror, draw);
                rechecks += std::count(flags.begin(), flags.end(), 2);
            }
#endif
            each(
                n,
                [&](int i) {
                    if (!keep[i])
                        return;
                    if (!flags.empty() && flags[i] != 2)
                        keep[i] = flags[i];
                    else
                        keep[i] = visible_keep(photo, rest[v], p + i * k, k, mirror, draw[i]);
                },
                128);
        }
    }
    Audit::capture("comb/" + std::to_string(turn) + "-keep-" + std::to_string(layer), keep.data(),
                   keep.size());
    int count = 0;
    for (int i = 0; i < n; i++)
        if (keep[i]) {
            if (count != i) {
                std::copy_n(b.p.data() + i * k, k, b.p.data() + count * k);
                b.tint[count] = b.tint[i];
                b.width[count] = b.width[i];
            }
            count++;
        }
    std::printf("graft layer %d kept %d of %d, %d uncertain projections reviewed\n", layer, count, n,
                rechecks);
    b.p.resize(count * k);
    b.tint.resize(count);
    b.width.resize(count);
    event(ctx, "hair.feather." + std::to_string(layer), start);
}
void Comb::decimate(Bundles &bundles) const {
    auto start = Clock::now();
    for (auto &b : bundles) {
        int k = b.steps, m = std::min(k, g.knot ? 22 : 10);
        int count = b.count();
        Points sampled(count * m);
        each(
            count,
            [&](int i) {
                const V *line = b.p.data() + k * i;
                for (int j = 0; j < m; j++) {
                    double t = (j == m - 1 ? 1 : j * (1. / (m - 1))) * (k - 1);
                    int h = std::min(int(t), k - 2);
                    sampled[i * m + j] = line[h] * (1 - (t - h)) + line[h + 1] * (t - h);
                }
            },
            128);
        b.steps = m;
        b.p.swap(sampled);
    }
    event(ctx, "hair.drawn", start);
}
namespace {
// Existing profiles without trait metadata use medium, wavy fibres.
double nape_drift(const Path &home) {
    auto file = home / "recipe.json";
    if (!std::filesystem::is_regular_file(file))
        return 1;
    NSDictionary *traits = skin::json(file)[@"hair_traits"];
    require(!traits || [traits isKindOfClass:NSDictionary.class], "invalid hair traits");
    NSString *kind = traits[@"pattern"] ?: @"wavy";
    NSString *size = traits[@"thickness"] ?: @"medium";
    NSNumber *curl = (@{@"straight":@.65, @"wavy":@1, @"curly":@1.15, @"coily":@1.25})[kind];
    NSNumber *width = (@{@"fine":@1.2, @"medium":@1, @"coarse":@.8})[size];
    require(curl && width, "unsupported hair pattern or thickness");
    return curl.doubleValue * width.doubleValue;
}

bool free_tip(V *p, int count, uint32_t i, const Knot &knot, double drift) {
    auto draw = [](uint32_t key, uint32_t factor) {
        return (key * factor + 1013904223u) / 4294967296.;
    };
    auto cell = [](double x) { return uint32_t(int64_t(std::floor(x/.34))); };
    V root = p[0];
    uint32_t key = cell(root[0])*73856093u + cell(root[1])*19349663u + cell(root[2])*83492791u;
    double tuft = draw(key, 2654435761u);
    double len = std::min(.70 + 1.34*tuft + .60*draw(i, 3266489917u), .60 * length(knot.mid-root));
    double side = draw(key, 2246822519u) - .5, scatter = draw(i, 1597334677u) - .5;
    double relax = drift * (.42 + .77 * draw(i, 3144134277u));
    double room = 1.06 + .12 * draw(i, 668265263u);
    for (int j = 1; j < count; ++j) {
        double t = double(j) / (count - 1);
        double back = .28 + .23 * tuft + .35 * scatter + .50*t - (.16 + .18*tuft)*t*t;
        double up = .91 - (.10 + relax) * t*t;
        double cross = .15 * ((root[0] > 0) - (root[0] < 0)) + drift * (.40*side + .56*scatter*t);
        p[j] = root + V{cross, -back, up} * (t*len);
    }
    // Use the selected fit's true directional bulge. A short free hair
    // can still end inside a knot when checked only against its centre.
    for (int pass = 0; pass <= 7; ++pass) {
        double depth = knot.deep(root);
        for (int j = 1; j < count; ++j)
            depth = std::min(depth, knot.deep(p[j]));
        if (depth >= room || pass == 7)
            return depth > 1.04 && length(p[count - 1] - root) > .32;
        for (int j = 1; j < count; ++j)
            p[j] = root + (p[j] - root) * .79;
    }
    return false;
}
} // namespace

// After head fitting, retain fine wisps while pulling the lower locks up toward
// the knot. Test between samples too, including free air and the opposite profile.
void Comb::nape(Bundles &bundles) const {
    if (!g.knot)
        return;
    auto start = Clock::now();
    for (size_t v = 0; v < g.views.size(); ++v) {
        auto &view = g.views[v];
        cv::Mat loose;
        auto light = photo::transmission(view, *g.knot, loose);
        if (light.empty())
            continue;
        require(bundles.size() >= 2, "missing hair layers");
        double drift = nape_drift(ctx.home);
        for (int layer : {0, 1}) {
            auto &b = bundles[layer];
            int k = b.steps, n = b.count();
            auto posed = carry(b.p);
            D strength(n), visible(n);
            each(n, [&](int i) {
                auto line = posed.data() + v * b.p.size() + i * k;
                for (bool mirror : {false, true}) {
                    V a = view.at(mirror ? flip(line[0]) : line[0]);
                    for (int j = 1; j < k; ++j) {
                        V c = view.at(mirror ? flip(line[j]) : line[j]);
                        for (double t : {0., .33, .66}) {
                            V p = a + (c-a) * t;
                            double q = view.read(light, p);
                            if (p[2] < view.read(view.far, p, 1e5) + .1) {
                                strength[i] = std::max(strength[i], q);
                                visible[i] = std::max(visible[i], view.read(loose,p));
                            }
                        }
                        a = c;
                    }
                }
            }, 128);
            Bundle kept(k);
            D arc(k);
            for (int i = 0; i < n; ++i) {
                double s = strength[i];
                double share = std::pow(1 - step(s, .035, .50), layer ? 5 : 2);
                if (!layer)
                    share = std::max(share, .32 + .21 * (1-s));
                bool escape = visible[i] > .08;
                if (escape)
                    share = layer ? 0 : .94 - .26 * s;
                double draw = (uint32_t(i) * 2654435761u + 12345u) / 4294967296.;
                if (draw >= share)
                    continue;
                V *p = b.p.data() + i * k;
                if (!layer && escape) {
                    // A follicle gives rise to a small tuft with staggered free ends.
                    b.width[i] *= .56 * (1 - .32 * step(s, .06, .55));
                    for (int j = 0; j < 3 + int(draw < .38); ++j)
                        if (free_tip(p, k, i + 104729u*j, *g.knot, drift))
                            kept.append(b, i, p);
                    continue;
                } else if (!layer && visible[i] > .015) {
                    for (int j = 1; j < k; ++j)
                        arc[j] = arc[j-1] + length(p[j]-p[j-1]);
                    double height = std::max(0., p[k-1][2]-p[0][2]);
                    double lift = std::min(.68, .21 * height) * step(visible[i], .015, .08);
                    for (int j = 1; j < k - 1; ++j)
                        p[j][2] += lift * step(arc[j], 0, 1.35) * step(arc[j] / std::max(.01, arc.back()), 1, .3);
                    b.width[i] *= 1 - .32 * step(s, .06, .55);
                }
                kept.append(b, i, p);
            }
            std::printf("nape layer %d kept %d of %d\n", layer, kept.count(), n);
            b = std::move(kept);
            event(ctx, "hair.nape." + std::to_string(layer), start);
            start = Clock::now();
        }
    }
}

// Chords of decimated locks can bridge a measured part even when both endpoints are hidden.
void Comb::separate(Bundles &bundles) const {
    require(bundles.size() >= 2 && openings.size() == g.views.size(), "missing parting evidence");
    for (int layer : {0, 1}) {
        auto start = Clock::now();
        auto &b = bundles[layer];
        int n = b.count(), k = b.steps;
        D strength(n);
        auto posed = carry(b.p);
        for (size_t v = 0; v < g.views.size(); ++v) {
            auto &view = g.views[v];
            cv::Mat mask;
            int size = 2 * std::max(1, int(std::nearbyint(.10 * view.near))) + 1;
            auto kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size});
            cv::dilate(openings[v], mask, kernel);
            mask *= .68;
            cv::max(mask, openings[v], mask);
            each(n, [&](int i) {
                auto line = posed.data() + v * b.p.size() + i * k;
                V a = view.at(line[0]);
                for (int j = 1; j < k; ++j) {
                    V c = view.at(line[j]);
                    for (int m = 1; m < 8; ++m) {
                        V p = a + (c-a) * (m / 8.);
                        double q = view.read(mask, p);
                        if (q > .02 && q > strength[i] && p[2] < view.read(view.far, p) + .1)
                            strength[i] = q;
                    }
                    a = c;
                }
            }, 128);
        }
        Bundle kept(k);
        for (int i = 0; i < n; ++i) {
            double draw = (uint32_t(i) * 2246822519u + 374761393u) / 4294967296.;
            if (draw >= (layer ? .96 : .66) * step(strength[i], .02, .054))
                kept.append(b, i, b.p.data() + i * k);
        }
        std::printf("separate layer %d kept %d of %d\n", layer, kept.count(), n);
        b = std::move(kept);
        event(ctx, "hair.separate." + std::to_string(layer), start);
    }
}
} // namespace hair
