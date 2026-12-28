#include "../../src/likeness/diagnostics/jaw/width.hpp"
// Solve camera and head parameters jointly across views.
// Solve the coupled camera, identity and elastic fit. Dense/sparse linear
// algebra stays in Accelerate. Camera masks use the selected raster device.
#include "bend.hpp"

namespace solve {
using Errors = std::vector<std::pair<std::string, D>>;
static double percentile(D values, double q) {
    require(!values.empty(), "empty residual group");
    std::sort(values.begin(), values.end());
    double pos = q * (values.size() - 1);
    return values[size_t(pos)] +
           (pos - std::floor(pos)) * (values[size_t(std::ceil(pos))] - values[size_t(pos)]);
}

struct Fit {
    const StageContext &ctx;
    Basis basis;
    Rim front, profile;
    Places places;
    std::vector<View> views;
    D x, guess, trust, moved, known;
    Errors errors;
    int rounds = 0;
    Fit(const StageContext &context, const fs::path &root)
        : ctx(context), basis(root / "models/heads"), front(basis, true), profile(basis, false),
          places(read_places(root / "src/likeness/shape/places.json", basis.n)), x(modes), guess(modes),
          trust(modes, unit), moved(3 * basis.n) {
        MarkFile marks(root / "models/heads/marks_106.npz");
        auto names = [NSMutableArray array];
        NSDictionary *page = match::ordered_json(ctx.home / "measured.json", names);
        skin::photos(ctx.home);
        require(names.count > 0 && names.count <= 16, "invalid view count");
        for (NSString *name in names) {
            auto &view = views.emplace_back(ctx.home, name, dict(page[name]), places, marks, basis.n);
            x.insert(x.end(), view.initial.begin(), view.initial.end());
            guess.insert(guess.end(), {view.initial[0], 0, 0, 0, 0, std::log(130.), 0});
            trust.insert(trust.end(), {unit / 4, unit / 6, unit / 6, 0, 0, unit / .25, 0});
        }
    }

    Pulls asks(const D &p, double reach, double odd, bool refresh) {
        Pulls pulls;
        errors.clear();
        for (int which = 0; which < int(views.size()); ++which) {
            auto &view = views[which];
            auto c = parameters(x, which);
            Camera cam = view.cam(c);
            Camera turned[7];
            for (int j = 0; j < 7; j++) {
                auto v = c;
                v[j] += touch[j];
                turned[j] = view.cam(v);
            }
            if (refresh) {
                const auto &rim = view.frontal() ? front : profile;
                rim.match_view(ctx, view, cam, p, basis.skin, reach * view.px);
            }
            auto add = [&](const char *kind, const Spot &spot, Pair gap, double off, Pair only, bool free,
                           int part, int axis) {
                V q = spot.get(p.data()), r = local(cam, q);
                Pair here = seen(cam, q);
                V j[2];
                for (int k = 0; k < 2; ++k)
                    j[k] = (row(cam, k) - row(cam, 2) * (r[k] / r[2])) * (cam.zoom / r[2]);
                double px = length(j[0]);
                double miss = free ? std::abs(dot(gap, only)) : length(gap);
                require(px > 0 && std::isfinite(miss) && off > 0, "invalid fit observation");
                if (axis == 0) {
                    std::string key = view.name + " " + kind;
                    if (errors.empty() || errors.back().first != key)
                        errors.emplace_back(key, D{});
                    errors.back().second.push_back(miss);
                }
                double e = miss / px / off / odd;
                double weight = unit / off * view.much / std::sqrt(1 + e * e);
                Pair dir = free ? only : Pair{double(axis == 0), double(axis == 1)};
                Params by_camera;
                for (int k = 0; k < 7; ++k)
                    by_camera[k] = dot(dir, seen(turned[k], q) - here) / touch[k] / px;
                auto way = (j[0] * dir[0] + j[1] * dir[1]) * (1 / px);
                pulls.push_back({spot, way, dot(gap, dir) / px, weight, by_camera, which,
                                 part < 0 ? -1 : 3 * which + part, only * (.05 / unit / view.much)});
            };
            auto sample = [&](const char *kind, const Sample &s, bool slide, int axis = 0) {
                auto gap = s.at - seen(cam, s.spot.get(p.data()));
                add(kind, s.spot, gap, s.off, s.across, slide, s.part, axis);
            };
            for (int j = 0; j < 2; j++)
                for (auto &s : view.spots)
                    sample("spot", s, false, j);
            for (auto &s : view.folds)
                sample("fold", s, true);
            for (auto &feature : view.lines)
                for (auto &spot : feature.spots) {
                    auto [gap, over] = feature.closest(seen(cam, spot.get(p.data())));
                    add("line", spot, gap, .03, over, true, -1, 0);
                }
            for (auto &s : view.rim)
                sample("rim", s, true);
        }
        return pulls;
    }

    D update(Elastic &cloth, const Pulls &pulls) {
        int n = int(pulls.size()), size = int(x.size()), nrhs = size + 1;
        require(n > 0 && n < 24000, "excessive or empty pull system");
        cloth.know(ctx, pulls);
        auto t = Clock::now();
        D g = cloth.common(pulls);
        D J(size_t(n) * size), firm(size_t(n) * nrhs);
        parallel((n + 15) / 16, [&](int block) {
            for (int i = block * 16; i < std::min(n, block * 16 + 16); i++) {
                auto &a = pulls[i];
                for (int k = 0; k < modes; k++)
                    J[k * n + i] = dot(a.way, a.spot.get(basis.ways.data() + size_t(k) * basis.dim));
                for (int k = 0; k < 7; k++)
                    J[(modes + 7 * a.view + k) * n + i] = a.camera[k];
                firm[n * size + i] = a.gap + dot(a.way, a.spot.get(moved.data()));
            }
        });
        std::copy(J.begin(), J.end(), firm.begin());
        note(ctx, "solve.assemble", t);
        t = Clock::now();
        int info = 0;
        dpotrf_("L", &n, g.data(), &n, &info);
        require(info == 0, "ill-conditioned pull matrix");
        dpotrs_("L", &n, &nrhs, g.data(), &n, firm.data(), &n, &info);
        require(info == 0, "pull backsolve failed");
        known.resize(size * size);
        D step(size);
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, size, size, n, 1, J.data(), n, firm.data(), n, 0,
                    known.data(), size);
        cblas_dgemv(CblasColMajor, CblasTrans, n, size, 1, J.data(), n, firm.data() + size * n, 1, 0,
                    step.data(), 1);
        for (int k = 0; k < size; ++k) {
            known[k * (size + 1)] += trust[k] * trust[k] + 1e-12;
            step[k] -= trust[k] * trust[k] * (x[k] - guess[k]);
        }
        int one = 1;
        I pivot_rows(size);
        dgesv_(&size, &one, known.data(), &size, pivot_rows.data(), step.data(), &size, &info);
        require(info == 0, "singular fit");
        D force(firm.begin() + size * n, firm.end());
        cblas_dgemv(CblasColMajor, CblasNoTrans, n, size, -1, firm.data(), n, step.data(), 1, 1, force.data(),
                    1);
        for (int k = 0; k < size; ++k) {
            x[k] += step[k];
            require(std::isfinite(x[k]), "nonfinite camera or blend update");
        }
        // Retain the LU factors and pivots for the uncertainty estimate.
        inverse_pivots = std::move(pivot_rows);
        note(ctx, "solve.normal", t);
        t = Clock::now();
        auto result = cloth.move(pulls, force);
        note(ctx, "solve.displace", t);
        return result;
    }
    I inverse_pivots;

    void confidence() {
        int n = int(x.size()), info = 0, len = 64 * n;
        D work(len);
        dgetri_(&n, known.data(), &n, inverse_pivots.data(), work.data(), &len, &info);
        require(info == 0, "camera uncertainty inversion failed");
        for (size_t i = 0; i < views.size(); ++i) {
            auto doubt = [&](int j) {
                double d = unit * std::sqrt(known[(modes + 7 * i + j) * (n + 1)]);
                require(std::isfinite(d), "invalid camera uncertainty");
                return d;
            };
            std::printf("%s%s sure to %.2f, %.2f, %.2f degrees and %.1f %% of the distance", i ? "; " : "",
                        views[i].name.c_str(), doubt(0), doubt(1), doubt(2), 100 * doubt(5));
        }
        std::puts("");
    }

    D follow(D p) const {
        D rest = basis.whole(x, {});
        std::map<int, I> other;
        auto &mesh = basis.mesh;
        for (size_t i = 0; i < mesh.kinds.size(); ++i) {
            if (!mesh.kinds[i])
                continue;
            for (int k = 0; k < 3; k++) {
                int v = mesh.faces[3 * i + k];
                if (!std::binary_search(basis.verts.begin(), basis.verts.end(), v))
                    other[mesh.kinds[i]].push_back(v);
            }
        }
        D skin;
        for (int v : basis.verts)
            skin.insert(skin.end(), rest.begin() + 3 * v, rest.begin() + 3 * v + 3);
        I attached;
        for (auto &[kind, group] : other) {
            I ids = unique(std::move(group));
            if (kind != 3 && kind != 4) {
                attached.insert(attached.end(), ids.begin(), ids.end());
                continue;
            }
            double xsum = 0;
            for (int v : ids)
                xsum += rest[3 * v];
            I points;
            for (std::string lid : {"lid_up_", "lid_low_"})
                for (auto &s : places.at(lid + (xsum > 0 ? "l" : "r")))
                    points.insert(points.end(), s.ids.begin(), s.ids.end());
            points = unique(std::move(points));
            V shift{};
            for (int v : points)
                shift = shift + vertex(moved.data(), v);
            for (int v : ids)
                for (int j = 0; j < 3; j++)
                    p[3 * v + j] = rest[3 * v + j] + shift[j] / points.size();
        }
        if (attached.empty())
            return p;
        D queries;
        for (int v : attached)
            queries.insert(queries.end(), rest.begin() + 3 * v, rest.begin() + 3 * v + 3);
        I neighbours(6 * attached.size());
        check(ll_near6(int(basis.verts.size()), skin.data(), int(attached.size()), queries.data(),
                       neighbours.data()));
        for (size_t i = 0; i < attached.size(); ++i) {
            int v = attached[i];
            V shift{};
            double total = 0;
            for (int k = 0; k < 6; k++) {
                int u = basis.verts[neighbours[6 * i + k]];
                double weight = 1 / (.05 + length(vertex(rest.data(), v) - vertex(rest.data(), u)));
                shift = shift + vertex(moved.data(), u) * weight;
                total += weight;
            }
            for (int j = 0; j < 3; ++j)
                p[3 * v + j] = rest[3 * v + j] + shift[j] / total;
        }
        return p;
    }
    D solve() {
        Elastic cloth(ctx, basis);
        D p = basis.whole(x, moved);
        for (int turn = 0; turn < 20; ++turn) {
            auto t = Clock::now();
            auto pulls = asks(p, std::max(.4, 1.5 * std::pow(.7, turn)),
                              std::max(4., 40 * std::pow(.5, turn)), turn <= 9);
            note(ctx, "solve.observe", t);
            moved = update(cloth, pulls);
            auto next = basis.whole(x, moved);
            double change = 0;
            for (int i = 0; i < basis.n; i++)
                change = std::max(change, length(vertex(next.data(), i) - vertex(p.data(), i)));
            p = std::move(next);
            rounds = turn + 1;
            std::printf("%s round %d: ", ctx.id.c_str(), rounds);
            for (size_t i = 0; i < errors.size(); ++i)
                std::printf("%s%s %.2f", i ? ", " : "", errors[i].first.c_str(),
                            percentile(errors[i].second, .5));
            std::printf(" px off; changed by up to %.2f mm; ", 10 * change);
            for (int i = 0; i < int(views.size()); ++i) {
                auto c = parameters(x, i);
                std::printf("%s%s yaw %.2f pitch %.2f roll %.2f far %.1f", i ? "; " : "",
                            views[i].name.c_str(), c[0], c[1], c[2], std::exp(c[5]));
            }
            std::puts("");
            std::fflush(stdout);
            note(ctx, "solve.round", t);
            if (change < .003 && turn > 9)
                break;
        }
        confidence();
        auto t = Clock::now();
        adjust_jaw(p, basis.verts, views, x);
        note(ctx, "solve.jaw", t);
        t = Clock::now();
        correct_front_jaw(ctx, p, basis.skin, views, x);
        note(ctx, "solve.front_jaw", t);
        asks(p, .4, 4, true);
        return follow(std::move(p));
    }
};

static void publish(const Fit &fit, const D &head) {
    auto home = fit.ctx.home / "shape";
    fs::create_directories(home);
    auto start = Clock::now();
    for (double x : head)
        require(std::isfinite(x), "invalid fitted point");
    std::string header =
        "{'descr': '<f8', 'fortran_order': False, 'shape': (" + std::to_string(head.size() / 3) + ", 3), }";
    header.append((64 - (header.size() + 11) % 64) % 64, ' ');
    header += '\n';
    auto npy = [NSMutableData dataWithBytes:"\x93NUMPY\1\0" length:8];
    uint16_t length = uint16_t(header.size());
    [npy appendBytes:&length length:2];
    [npy appendBytes:header.data() length:header.size()];
    [npy appendBytes:head.data() length:head.size() * sizeof(double)];
    auto json = [NSMutableData data];
    [json appendBytes:"{" length:1];
    for (int i = 0; i < int(fit.views.size()); ++i) {
        auto &view = fit.views[i];
        auto params = parameters(fit.x, i);
        auto c = view.cam(params);
        NSDictionary *doc = @{
            @"yaw" : @(params[0]),
            @"pitch" : @(params[1]),
            @"roll" : @(params[2]),
            @"zoom" : @(c.zoom),
            @"at" : @[ @(c.at[0]), @(c.at[1]), @(c.at[2]) ],
            @"size" : @[ @(c.width), @(c.height) ],
            @"mid" : @[ @(c.mid[0]), @(c.mid[1]) ]
        };
        require([NSJSONSerialization isValidJSONObject:doc], "invalid fitted camera");
        NSData *key = [NSJSONSerialization dataWithJSONObject:@(view.name.c_str())
                                                      options:NSJSONWritingFragmentsAllowed
                                                        error:nullptr];
        NSData *value =
            [NSJSONSerialization dataWithJSONObject:doc
                                            options:NSJSONWritingSortedKeys | NSJSONWritingPrettyPrinted
                                              error:nullptr];
        require(key && value, "cannot encode camera");
        if (i)
            [json appendBytes:"," length:1];
        [json appendData:key];
        [json appendBytes:":" length:1];
        [json appendData:value];
    }
    [json appendBytes:"}\n" length:2];
    NSMutableDictionary *stats = [NSMutableDictionary dictionary];
    for (const auto &[name, values] : fit.errors) {
        std::printf("%s: %s: %zu places, half within %.2f px, 95 of 100 within %.1f px\n", fit.ctx.id.c_str(),
                    name.c_str(), values.size(), percentile(values, .5), percentile(values, .95));
        auto series = [NSMutableArray array];
        for (double v : values)
            [series addObject:@(v)];
        stats[@(name.c_str())] = series;
    }
    if (const char *dir = std::getenv("LIKENESS_TRACE")) {
        NSDictionary *diag = @{@"rounds" : @(fit.rounds), @"errors" : stats};
        NSData *data = [NSJSONSerialization dataWithJSONObject:diag
                                                       options:NSJSONWritingSortedKeys
                                                         error:nullptr];
        fs::path file = fs::path(dir) / "solve_errors.json";
        require([data writeToFile:@(file.c_str()) atomically:YES], "cannot write solve diagnostics");
    }
    require([npy writeToFile:@((home / "head.npy").c_str()) atomically:YES], "cannot publish solved head");
    require([json writeToFile:@((home / "cameras.json").c_str()) atomically:YES], "cannot publish cameras");
    note(fit.ctx, "solve.publish", start);
}
} // namespace solve

void stage_solve(const StageContext &ctx) {
    auto t = Clock::now();
    solve::Fit fit(ctx, ctx.home.parent_path().parent_path());
    match::note(ctx, "solve.load", t);
    auto result = fit.solve();
    solve::report_width(ctx, fit.basis, result, fit.views, fit.x);
    solve::publish(fit, result);
}
