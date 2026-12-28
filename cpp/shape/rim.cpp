// Project landmarks and trace visible face contours.
#include "rim.hpp"

namespace solve {
Params parameters(const D &x, int view) {
    Params out;
    std::copy_n(x.data() + modes + 7 * view, 7, out.begin());
    return out;
}

V row(const Camera &cam, int k) { return vertex(cam.axes.data(), k); }

V local(const Camera &cam, V q) {
    V d = q - cam.at;
    return {dot(d, row(cam, 0)), dot(d, row(cam, 1)), dot(d, row(cam, 2))};
}

Pair seen(const Camera &cam, V q) {
    auto p = local(cam, q);
    require(p[2] > 0, "behind fitted camera");
    return {cam.mid[0] + cam.zoom * p[0] / p[2], cam.mid[1] + cam.zoom * p[1] / p[2]};
}

std::pair<Pair, Pair> Feature::closest(Pair xy) const {
    double best = INFINITY;
    Pair gap{}, over{};
    for (auto &curve : parts)
        for (size_t i = 0; i + 1 < curve.size(); i++) {
            Pair seg = curve[i + 1] - curve[i], rel = xy - curve[i];
            double t = std::clamp(dot(rel, seg) / std::max(dot(seg, seg), 1e-9), 0., 1.);
            Pair g = seg * t - rel;
            double cost = dot(g, g);
            if (cost >= best)
                continue;
            Pair wide = curve[std::min(i + 3, curve.size() - 1)] - curve[i < 2 ? 0 : i - 2];
            best = cost;
            gap = g;
            over = normal(Pair{wide[1], -wide[0]});
        }
    require(std::isfinite(best), "invalid lip or lid line");
    return {gap, over};
}

Camera View::cam(Params v) const {
    double far = std::exp(v[5]), scale = std::exp(v[6]);
    require(std::isfinite(far * scale) && far > 0 && scale > 0, "invalid fitted range");
    Camera c{width,       height,
             far * scale, {(width - 1) * .5, (height - 1) * .5},
             {},          match::axes(v[0] * deg, v[1] * deg, v[2] * deg)};
    c.at = pivot - row(c, 2) * far - row(c, 0) * ((v[3] - c.mid[0]) / scale) -
           row(c, 1) * ((v[4] - c.mid[1]) / scale);
    return c;
}

View::View(const fs::path &home, NSString *key, NSDictionary *item, const Places &places,
           const MarkFile &marks, int n) {
    name = key.UTF8String;
    much = frontal() ? 1 : .5;
    NSDictionary *first = dict(item[@"camera"]), *got = dict(item[@"places"]);
    auto camera = match::camera(first);
    width = camera.width;
    height = camera.height;
    auto size = vec<2>(item[@"size"]);
    require(size[0] == width && size[1] == height, "photo and camera dimensions do not agree");
    double far = length(camera.at - pivot);
    px = camera.zoom / far;
    auto mid = seen(camera, pivot);
    double yaw = num(first[@"yaw"]);
    initial = {
        yaw,
        num(first[@"pitch"] ?: @0),
        num(first[@"roll"] ?: @0),
        mid[0],
        mid[1],
        std::log(far),
        std::log(px)
    };
    int turn = 0;
    for (int a : {45, 60, 75, 90, -45, -60, -75, -90})
        if (std::abs(yaw - a) < std::abs(yaw - turn))
            turn = a;
    auto ids = marks.read<int>("ids", turn, 3);
    auto weights = marks.read<double>("share", turn, 3);
    auto spread = marks.read<double>("spread", turn, 1);
    auto observed = line(dict(got[@"marks"])[@"at"]);
    require(observed.size() == 106, "expected all 106 marks");
    auto get = [&](const std::string &s) -> NSDictionary * {
        id value = got[@(s.c_str())];
        return value ? dict(value) : nil;
    };
    auto reliable = [](NSDictionary *obj) {
        if (!obj)
            return false;
        NSArray *sure = array(obj[@"sure"]);
        for (id value in sure)
            if (num(value) <= 0)
                return false;
        return sure.count > 0;
    };
    bool better = false;
    for (NSString *s in @[ @"lip_up_l", @"lip_up_r" ]) {
        if (got[@"outline_skin"] && got[s]) {
            NSArray *sure = array(dict(got[s])[@"sure"]);
            if (sure.count && num(sure[0]) > 0)
                better = true;
        }
    }
    for (int i = 0; i < 106; i++) {
        Spot spot{};
        for (int j = 0; j < 3; ++j) {
            int a = 3 * i + j;
            require(ids[a] >= 0 && ids[a] < n && std::isfinite(weights[a]), "invalid mark vertex");
            spot.ids[j] = ids[a];
            spot.weights[j] = weights[a];
        }
        require(std::isfinite(spread[i]), "invalid mark confidence");
        if ((i >= 43 && i < 52) || i >= 97)
            spread[i] = std::hypot(spread[i], .6);
        spots.push_back({spot, observed[i], std::hypot(spread[i], .04) * (better ? 5 : 1)});
    }
    for (std::string s : {"l", "r"})
        for (std::string prefix : {"lid_up_", "lid_low_", "lip_up_", "lip_low_"}) {
            auto group = prefix + s;
            Feature feature{places.at(group), {}};
            std::vector<std::string> keys{group};
            if (prefix == "lip_up_")
                keys.insert(keys.begin(), "lip_dip_" + s);
            for (auto &k : keys) {
                auto one = get(k);
                if (!one)
                    continue;
                if (!reliable(one)) {
                    feature.parts.clear();
                    break;
                }
                feature.parts.push_back(line(one[@"at"]));
            }
            if (!feature.parts.empty())
                lines.push_back(std::move(feature));
        }
    Line ears;
    std::array<std::string, 3> names{"ear_l", "ear_r", "nose"};
    for (int part = 0; part < 3; ++part)
        if (auto one = get(names[part])) {
            auto at = line(one[@"at"]);
            // Visible lobes have their own silhouette edges in front. Keep fold observations in both views.
            if (part != 2 && !frontal())
                ears.insert(ears.end(), at.begin(), at.end());
            NSArray *sure = array(one[@"sure"], at.size());
            I keep;
            for (int i = 0; i < int(at.size()); ++i)
                if (num(sure[i]) > .05)
                    keep.push_back(i);
            if (keep.empty())
                continue;
            keep = thin(keep, 160);
            NSArray *points = array(one[@"points"], at.size()), *across = array(one[@"across"], at.size());
            for (int i : keep) {
                int j = index(points[i], n);
                double off = .06 / num(sure[i]) * std::sqrt(std::max(1., keep.size() / 40.));
                folds.push_back({{{j, j, j}, {1, 0, 0}}, at[i], off, vec<2>(across[i]), part});
            }
        }
    for (std::string base : {"lip_", "lid_"})
        for (std::string s : {"l", "r"}) {
            auto upper = get(base + "up_" + s), lower = get(base + "low_" + s);
            if (!reliable(upper) || !reliable(lower))
                continue;
            auto a = line(upper[@"at"]), b = line(lower[@"at"]);
            require(!a.empty() && !b.empty(), "empty corner line");
            Line meet;
            for (auto u : {a.front(), a.back()})
                for (auto v : {b.front(), b.back()})
                    if (length(u - v) < .15 * px)
                        meet.push_back((u + v) * .5);
            std::stable_sort(meet.begin(), meet.end(), [&](Pair u, Pair v) {
                return length(u - observed[86]) < length(v - observed[86]);
            });
            std::string outer = base == "lip_" ? "lip_corner_" : "lid_end_";
            if (!meet.empty())
                spots.push_back({places.at(outer + s).at(0), meet.back(), .05});
            if (base == "lid_" && meet.size() > 1)
                spots.push_back({places.at("eye_in_" + s).at(0), meet.front(), .05});
        }
    if (auto zone = get("outline_skin")) {
        auto curve = line(zone[@"at"]);
        if (curve.size() > 5)
            trace(curve, ears, skin::image(skin::input_path(home, item[@"areas"]), width, height, 1),
                  observed, zone[@"sure"] ? array(zone[@"sure"], curve.size()) : nil,
                  skin::image(skin::input_path(home, item[@"photo"]), width, height));
    }
}

void View::trace(Line curve, const Line &ears, const skin::Bytes &mask, const Line &marks, NSArray *sure,
                 const skin::Bytes &rgb) {
    Line normals(curve.size());
    I keep;
    int n = int(curve.size());
    for (int begin = 0; begin < n;) {
        int end = begin + 1;
        while (end < n && length(curve[end] - curve[end - 1]) <= .4 * px)
            ++end;
        if (end - begin > 4)
            for (int i = begin; i < end; i++) {
                auto pt = curve[i];
                if (pt[0] <= 6 || pt[1] <= 6 || pt[0] >= width - 7 || pt[1] >= height - 7)
                    continue;
                Pair grad{};
                for (int j = -2; j <= 2; j++) {
                    int k = std::clamp(i + j, begin, end - 1);
                    int b = std::min(k + 1, end - 1), a = std::max(k - 1, begin);
                    grad = grad + (curve[b] - curve[a]) * (.2 / (b - a));
                }
                Pair dir = normal(Pair{grad[1], -grad[0]});
                if (length(dir) <= .5)
                    continue;
                if (std::any_of(ears.begin(), ears.end(),
                                [&](Pair other) { return length(other - pt) <= .5 * px; }))
                    continue;
                int x = int(std::nearbyint(pt[0] + 5 * dir[0])), y = int(std::nearbyint(pt[1] + 5 * dir[1]));
                normals[i] = mask[y * width + x] ? dir * (-1) : dir;
                keep.push_back(i);
            }
        begin = end;
    }
    auto adjusted = curve;
    D verified(curve.size(), NAN);
    if (sure)
        refine_jaw(adjusted, normals, keep, marks, sure, rgb, width, px, initial[0], &verified);
    for (int i : thin(keep, 260)) {
        outline.push_back(curve[i]);
        out.push_back(normals[i]);
        jaw.push_back(verified[i]);
    }
}

bool ear_point(V p) {
    auto [x, y, z] = p;
    return std::abs(x) > 7.3 && y > -3 && y < 2.3 && z > 172.5 && z < 181.5;
}

Rim::Rim(const Basis &basis, bool frontal) {
    auto use = [&](int i) {
        auto p = vertex(basis.mesh.mean.data(), i);
        return p[2] > 158.5 && (frontal || !ear_point(p));
    };
    const auto &f = basis.skin.faces;
    for (size_t i = 0; i < f.size(); i += 3)
        if (use(f[i]) && use(f[i + 1]) && use(f[i + 2]))
            triangles.push_back({f[i], f[i + 1], f[i + 2]});
    std::vector<std::pair<Edge, int>> edges;
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < int(triangles.size()); ++i) {
            int u = triangles[i][j], v = triangles[i][(j + 1) % 3];
            edges.push_back({{std::min(u, v), std::max(u, v)}, i});
        }
    std::stable_sort(edges.begin(), edges.end(), [](auto a, auto b) { return a.first < b.first; });
    for (size_t i = 1; i < edges.size(); ++i)
        if (edges[i - 1].first == edges[i].first)
            sides.push_back({edges[i].first, edges[i - 1].second, edges[i].second});
    require(!sides.empty(), "missing silhouette edges");
}

void Rim::match_view(const StageContext &ctx, View &view, const Camera &cam, const D &p, const Mesh &mesh,
                     double reach) const {
    view.rim.clear();
    if (view.outline.empty())
        return;
    std::vector<V> normal3(triangles.size());
    D sign(triangles.size());
    double flux = 0;
    V centre{}, sum{}, average{};
    for (int i = 0; i < int(p.size() / 3); i++)
        average = average + vertex(p.data(), i);
    average = average * (3. / p.size());
    for (size_t i = 0; i < triangles.size(); i++) {
        auto [u, v, w] = triangles[i];
        V a = vertex(p.data(), u), b = vertex(p.data(), v), c = vertex(p.data(), w);
        normal3[i] = cross(b - a, c - a);
        V mid = (a + b + c) * (1. / 3);
        flux += dot(mid, normal3[i]);
        centre = centre + mid;
        sum = sum + normal3[i];
        sign[i] = dot(normal3[i], mid - cam.at);
    }
    double orient = flux > dot(centre, sum) / triangles.size() ? 1 : -1;
    double k = 12 * length(cam.at - average) / cam.zoom;
    Camera small = cam;
    require(k > 0 && std::isfinite(k) && cam.width * k < 16384 && cam.height * k < 16384,
            "invalid contour sensor");
    small.width = int(std::ceil(cam.width * k));
    small.height = int(std::ceil(cam.height * k));
    small.zoom *= k;
    for (auto &v : small.mid)
        v = (v + .5) * k - .5;
    D depth;
    match::raster(ctx, small, mesh, p, depth);
    struct Candidate {
        Edge edge;
        Pair at, dir;
    };
    std::vector<Candidate> candidates;
    for (auto [edge, i, j] : sides) {
        if ((orient * sign[i] < 0) == (orient * sign[j] < 0))
            continue;
        V a = (normal3[i] + normal3[j]) * orient;
        Pair dir = normal(Pair{dot(a, row(cam, 0)), dot(a, row(cam, 1))});
        auto at = seen(cam, (vertex(p.data(), edge[0]) + vertex(p.data(), edge[1])) * .5);
        bool free = true;
        for (double shift : {1.5, 2.5}) {
            double x = std::nearbyint((at[0] + .5) * k - .5 + dir[0] * shift);
            double y = std::nearbyint((at[1] + .5) * k - .5 + dir[1] * shift);
            if (x >= 0 && y >= 0 && x < small.width && y < small.height &&
                std::isfinite(depth[int(y) * small.width + int(x)]))
                free = false;
        }
        if (free)
            candidates.push_back({edge, at, dir});
    }
    for (size_t i = 0; i < view.outline.size(); i++) {
        auto dir = view.out[i];
        double best = INFINITY;
        Edge e{};
        for (auto &c : candidates) {
            auto d = c.at - view.outline[i];
            double away = std::abs(dot(d, dir)), along = std::abs(d[1] * dir[0] - d[0] * dir[1]);
            if (dot(dir, c.dir) > .55 && along < reach / 4 && away < reach && away + .5 * along < best) {
                e = c.edge;
                best = away + .5 * along;
            }
        }
        if (std::isfinite(best))
            view.rim.push_back({{{e[0], e[1], e[0]}, {.5, .5, 0}}, view.outline[i], 0, dir, -1, view.jaw[i]});
    }
    for (auto &r : view.rim)
        r.off = .04 * std::sqrt(std::max(1., view.rim.size() / 80.));
}
} // namespace solve
