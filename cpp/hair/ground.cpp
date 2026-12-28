// Scatter roots once on the posed scalp and propagate visible coverage over a sparse graph.
#include "hair/ground.hpp"
#include <opencv2/imgproc.hpp>

namespace hair {
bool ear_patch(const float *uv) {
    float u = (uv[0] + uv[2] + uv[4]) / 3.f, v = (uv[1] + uv[3] + uv[5]) / 3.f;
    u = std::min(u, 1 - u);
    return square((u - .147f) / .056f) + square((v - .463f) / .112f) < 1;
}
bool scalp_patch(const Mesh &mesh, size_t i) {
    if (mesh.kinds[i] != 0)
        return false;
    auto uv = mesh.uv.data() + 6 * i;
    auto f = mesh.faces.data() + 3 * i;
    auto mid = (at(mesh.mean, f[0]) + at(mesh.mean, f[1]) + at(mesh.mean, f[2])) / 3;
    float u = (uv[0] + uv[2] + uv[4]) / 3.f, v = (uv[1] + uv[3] + uv[5]) / 3.f;
    bool mouth = std::min(u, 1 - u) < .12f && v < .16f && mid[2] < 182;
    return !ear_patch(uv) && !mouth && mid[2] > 158 && mid[1] < 13;
}
constexpr int Many = 60000;
Ground::Ground(const StageContext &context, bool photographic, bool silver_matte)
    : ctx(context), photo_hairline(photographic), current_fit(!LL_LEGACY_GROUND), chance(7) {
    const auto stand = fitted_stand(ctx.home / "shape");
    auto start = Clock::now();
    const auto measured = start;
    Mesh mesh = match::heads("models/heads", true);
    D worn = match::read_head(ctx.home / "shape/worn.npy", mesh.mean.size());
    require(std::all_of(worn.begin(), worn.end(), [](double v) { return std::isfinite(v); }),
            "non-finite worn vertex");
    auto cams = skin::json(ctx.home / "shape/cameras.json"), page = skin::photos(ctx.home);
    require(cams[@"front"] && cams.count == (cams[@"side"] ? 2 : 1), "invalid hair cameras");
    event(ctx, "hair.load", start);
    for (NSString *name in @[ @"front", @"side" ])
        if (cams[name]) {
            require([page[name] isKindOfClass:NSDictionary.class], "missing measured hair photo");
            // Use the same measured eye exclusion in hair, coat and the diagnostic probe.
            views.emplace_back(ctx, mesh, stand, name, page[name], match::camera(cams[name]), current_fit,
                               silver_matte);
        }
    start = Clock::now();
    Mesh skinMesh;
    D areas;
    I choices;
    std::array<I, 2> near_ear;
    for (int i = 0; i < int(mesh.kinds.size()); i++)
        if (mesh.kinds[i] == 0) {
            const auto *f = &mesh.faces[3 * i];
            auto uv = &mesh.uv[6 * i];
            float u = (uv[0] + uv[2] + uv[4]) / 3.f;
            if (ear_patch(uv) && photo_hairline) {
                auto &indices = near_ear[u >= .5];
                indices.insert(indices.end(), f, f + 3);
            }
            if (scalp_patch(mesh, i)) {
                V a = at(worn, f[0]);
                areas.push_back(.5 * length(cross(at(worn, f[1]) - a, at(worn, f[2]) - a)));
                choices.push_back(int(skinMesh.kinds.size()));
            }
            skinMesh.kinds.push_back(0);
            skinMesh.faces.insert(skinMesh.faces.end(), f, f + 3);
        }
    for (int side = 0; side < 2; ++side) {
        auto &ids = near_ear[side];
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (int id : ids)
            ears[side].push_back(at(worn, id));
    }
    area = std::accumulate(areas.begin(), areas.end(), 0.);
    auto indices = chance.sample(areas, Many);
    Points weights(Many);
    for (auto &v : weights) {
        v = {chance.exponential(), chance.exponential(), chance.exponential()};
        // NumPy normalizes the three Dirichlet samples with one reciprocal.
        v = v * (1. / (v[0] + v[1] + v[2]));
    }
    auto place = [&](const D &positions) {
        D normals = match::normals(positions, skinMesh);
        std::pair<Points, Points> s{Points(Many), Points(Many)};
        each(Many, [&](int i) {
            auto f = &skinMesh.faces[3 * choices[indices[i]]];
            for (int k = 0; k < 3; k++) {
                s.first[i] = s.first[i] + at(positions, f[k]) * weights[i][k];
                s.second[i] = s.second[i] + at(normals, f[k]) * weights[i][k];
            }
            s.second[i] = unit(s.second[i]);
        });
        return s;
    };
    std::tie(p, n) = place(worn);
    for (auto &v : views)
        held.push_back(place(D(v.points.begin(), v.points.begin() + worn.size())));
    tree = Tree(p);
    event(ctx, "hair.scatter", start);
    start = Clock::now();
    covered();
    event(ctx, "hair.scalp", start);
    start = Clock::now();
    if (views.size() > 1)
        knot = find_knot(views[1]);
    event(ctx, "hair.knot", start);
    fit_height();
    start = Clock::now();
    shade();
    event(ctx, "hair.shade", start);
    event(ctx, current_fit ? "hair.ground.current" : "hair.ground.legacy", measured);
}
std::tuple<V, V, int> Ground::near(V xyz) const {
    int j = tree.query<1>(xyz).ids[0];
    return {xyz - n[j] * dot(xyz - p[j], n[j]), n[j], j};
}

std::pair<Points, Points> Ground::twin(int view_index) const {
    const auto &positions = held.at(view_index).first;
    std::pair<Points, Points> out{Points(Many), Points(Many)};
    each(
        Many,
        [&](int i) {
            V target = flip(p[i]);
            auto q = tree.query<4>(target);
            V shift{};
            double total = 0;
            for (int j = 0; j < 4; j++) {
                double w = 1 / std::max(.001, q.d[j]);
                int k = q.ids[j];
                shift = shift + (positions[k] - p[k]) * w;
                total += w;
            }
            out.first[i] = target + shift / total;
            out.second[i] = flip(n[i]);
        },
        512);
    return out;
}

void Ground::shade() {
    tone = {};
    for (const auto &view : views) {
        cv::Mat depth;
        cv::distanceTransform(view.hair, depth, cv::DIST_L2, 5);
        D skinSamples, deep;
        Points samples;
        for (int i = 0; i < view.w * view.h; i++) {
            V c = view.colour.ptr<V>()[i];
            double mean = (c[0] + c[1] + c[2]) / 3;
            if (view.area.data[i] == 1 && view.cover.ptr<double>()[i] < .05)
                skinSamples.push_back(mean);
            if (depth.ptr<float>()[i] > .5 * view.near) {
                deep.push_back(mean);
                samples.push_back(c);
            }
        }
        require(!skinSamples.empty() && !deep.empty(), "missing bare skin or deep hair for shade");
        double light = percentile(skinSamples) / .35, cut = percentile(deep);
        require(light > 0, "invalid skin light for shade");
        std::array<D, 3> tones;
        for (V c : samples)
            if ((c[0] + c[1] + c[2]) / 3 <= cut) {
                for (int j = 0; j < 3; j++)
                    tones[j].push_back(c[j] / light);
            }
        for (int j = 0; j < 3; j++)
            tone[j] += percentile(tones[j]);
    }
    for (auto &v : tone)
        v = std::max(.003, v / views.size());
}

void Ground::covered() {
    D sure(Many), said(Many);
    for (int j = 0; j < int(views.size()); j++) {
        auto &v = views[j];
        cv::Mat wall = (v.area == 0) & 1;
        // SciPy keeps the intermediate coverage in the source's single precision.
        cv::Mat soft;
        v.cover.convertTo(soft, CV_32F);
        smooth(soft, .06 * v.near).convertTo(soft, CV_64F);
        auto accumulate = [&](const auto &positions, double scale) {
            each(Many, [&](int i) {
                V pos = positions.first[i], q = v.at(pos);
                if (v.read(wall, q, 1.) >= .01)
                    return;
                double known = std::pow(v.sees(pos, positions.second[i]), 1.5) * scale;
                sure[i] += known;
                said[i] += known * v.read(soft, q);
            });
        };
        accumulate(held[j], 1.);
        if (v.name == "side")
            accumulate(twin(j), .15);
    }
    double low = p[0][2];
    for (auto v : p)
        low = std::min(low, v[2]);
    for (int i = 0; i < Many; i++) {
        said[i] /= std::max(sure[i], 1e-6);
        sure[i] = std::min(1., sure[i]) + 1e-6;
        if (p[i][2] < low + 1) {
            sure[i] = 1;
            said[i] = 0;
        }
    }
    cover = coverage(sure, std::move(said));

    // Discard tiny disconnected islands, including stray eyebrow roots.
    I group(Many, -1), stack, adjacent;
    int occupied = 0;
    for (double v : cover)
        occupied += v > SOME;
    for (int i = 0; i < Many; i++)
        if (cover[i] > SOME && group[i] < 0) {
            group[i] = i;
            stack = {i};
            for (size_t k = 0; k < stack.size(); k++) {
                tree.within(p[stack[k]], .4, adjacent);
                for (int j : adjacent)
                    if (cover[j] > SOME && group[j] < 0) {
                        group[j] = i;
                        stack.push_back(j);
                    }
            }
            if (stack.size() < .1 * occupied)
                for (int j : stack)
                    cover[j] = 0;
        }
    Points empty;
    for (int i = 0; i < Many; i++)
        if (cover[i] < .5)
            empty.push_back(p[i]);
    Tree bare(empty);
    edge.resize(Many);
    each(
        Many, [&](int i) { edge[i] = cover[i] < .5 ? 0 : bare.query<1>(p[i]).d[0]; }, 512);
}
} // namespace hair
