// Place and groom lashes along the fitted eyelids.
// Grow lashes from the two high-resolution eye masks, retaining the
// strand order, fan, colour and topology of the reference generator.
#include "distribution.hpp"
#include "packed_clearance.hpp"
namespace hair {
namespace {
Points edge(const D &p, const Mesh &m, const std::vector<int64_t> &face, const D &weights, int w, int kind,
            int up) {
    Points line;
    for (int x = 0; x < w; x++) {
        int first = w, last = -1, count = 0;
        for (int y = 0; y < w; y++) {
            int id = int(face[y * w + x]);
            if (id >= 0 && m.kinds[id] == kind) {
                first = std::min(first, y);
                last = y;
                count++;
            }
        }
        if (count < 3)
            continue;
        int y = up > 0 ? first - 2 : last + 2;
        require(y >= 0 && y < w && face[y * w + x] >= 0, "eyelid edge outside head");
        int pos = y * w + x;
        V q{};
        for (int j = 0; j < 3; j++)
            q = q + at(p, m.faces[face[pos] * 3 + j]) * weights[pos * 3 + j];
        line.push_back(q);
    }
    int n = int(line.size());
    require(n >= 3, "eye surface too small for lashes");
    std::sort(line.begin(), line.end(), [](V a, V b) { return std::abs(a[0]) < std::abs(b[0]); });
    Points out(40);
    int radius = std::max(3, n / 20);
    for (int i = 0; i < 40; i++) {
        int k = int((n - 1) / 39. * i);
        if (i == 39)
            k = n - 1;
        for (int j = -radius; j <= radius; j++)
            out[i] = out[i] + line[std::clamp(k + j, 0, n - 1)] / (2 * radius + 1.);
    }
    return out;
}

Bundle lashes(Random &rng, const Points &line, D &far, V ball, int side, int up) {
    const bool upper = up > 0;
    const double firstRoot = upper ? .12 : .25, lastRoot = upper ? .98 : .92;
    const double occupied = (lastRoot - firstRoot) * far.back();
    const int n = std::clamp(int(std::lround(occupied / (upper ? .020 : .028))), 24, upper ? 162 : 90);
    auto spacing = rng.uniform(n, .26, .74);
    auto awayShift = rng.uniform(n), upShift = rng.uniform(n), lengths = rng.uniform(n, .6, 1.08);
    auto variation = rng.normals(n);
    auto widths = rng.uniform(n, .8, 1.15);
    Bundle bundle(9, n);
    for (int i = 0; i < n; i++) {
        const double u = std::lerp(firstRoot, lastRoot, (i + spacing[i]) / n);
        double target = u * far.back();
        int k = int(std::upper_bound(far.begin(), far.end(), target) - far.begin());
        require(k > 0 && k < int(far.size()), "invalid lid length");
        V point = line[k - 1] + (line[k] - line[k - 1]) * ((target - far[k - 1]) / (far[k] - far[k - 1]));
        V away = unit(point - ball);
        V root = point + away * (.05 * awayShift[i]) + V{0, 0, up * upShift[i] * .03};
        V ahead = unit({away[0] * .35 + side * (u - .36) * 1.25, away[1], away[2] * .15});
        double shape = u < .3    ? .3 + .4 * u / .3
                       : u < .75 ? .7 + .3 * (u - .3) / .45
                                  : 1. - .05 * (u - .75) / .25;
        // Long fibres alternate with shorter backing fibres. Both follow the
        // measured rim and point outward without converging in bunches.
        const bool guard = upper && i % 3 == 1;
        double size = (upper ? (guard ? .92 : .74) : .40) * shape * lengths[i];
        V first = {0, 0, upper ? -.46 - .19 * u : -.55};
        V scatter = variation[i] * .035;
        for (int j = 0; j < 9; j++) {
            double t = j / 8.;
            bundle.p[9 * i + j] = root + ((ahead + first + scatter) * (t * .8) +
                                          V{0, 0, (up > 0 ? .70 : -.35) * .45 * std::pow(t, 2.2)}) *
                                             size;
        }
        bundle.width[i] = (upper ? (guard ? .0080 : .0064) : .0045) * widths[i];
        bundle.tint[i] = {.010, .007, .006};
    }
    return bundle;
}
// Estimate how much farther the visible far-eye lashes reach beyond the bridge.
// A broad shadow, a dark background or a detached fleck cannot set lash length.
double profile(const StageContext &ctx, NSDictionary *cams, const Stand &stand, const Mesh &mesh,
               const Bundles &bundles) {
    auto recipe = ctx.home / "recipe.json";
    if (!std::filesystem::is_regular_file(recipe))
        return 0;
    NSDictionary *request = skin::json(recipe)[@"lashes"];
    if (![request isKindOfClass:NSDictionary.class] || request[@"profile"] != (__bridge id)kCFBooleanTrue)
        return 0;
    auto pose = ctx.home / "shape/posed_side_head.bin";
    if (!cams[@"side"] || !std::filesystem::is_regular_file(pose) ||
        !std::filesystem::is_regular_file(ctx.home / "measured.json"))
        return 0;
    auto cam = match::camera(cams[@"side"]);
    if (std::abs(cam.axes[1]) < .96)
        return 0;
    NSDictionary *item = skin::photos(ctx.home)[@"side"];
    if (!item)
        return 0;
    const int h = cam.height, w = cam.width;
    require(w >= 3 && h >= 3 && w <= 16384 && h <= 16384, "invalid profile size");
    int sign = cam.axes[1] < 0 ? 1 : -1;
    double far = 0, leading = 0, top = 0;
    for (int upper : {0, 2}) {
        const auto &b = bundles[upper];
        double sum = 0, first = w, row = h;
        for (int i = 0; i < int(b.p.size()); i++) {
            auto xy = seen(cam, b.p[i]);
            require(xy[2] > 1 && std::isfinite(xy[0]) && std::isfinite(xy[1]), "invalid profile projection");
            if (i % b.steps == 0)
                row = std::min(row, xy[1]);
            if ((i + 1) % b.steps == 0)
                first = std::min(first, sign > 0 ? xy[0] : w - 1 - xy[0]);
            sum += xy[2];
        }
        if (sum / b.p.size() > far) {
            far = sum / b.p.size();
            leading = first;
            top = row;
        }
    }
    double scale = cam.zoom / far;
    if (scale < 12 || scale >= std::min(w, h) || top < 0 || top >= h)
        return 0;
    int centre = std::nearbyint(top + .1 * scale), radius = std::nearbyint(.5 * scale);
    int outside = std::nearbyint(1.2 * scale), back = std::nearbyint(.75 * scale);
    if (centre <= radius || centre >= h - radius || outside >= w)
        return 0;
    NSData *data = skin::read_data(pose);
    require(data.length == mesh.mean.size() * sizeof(float), "posed head size mismatch");
    const auto *v = static_cast<const float *>(data.bytes);
    D p(mesh.mean.size()), depth;
    for (size_t i = 0; i < p.size(); i += 3) {
        V offset = V{v[i], v[i + 1], v[i + 2]} - stand.end;
        for (int j = 0; j < 3; j++) {
            p[i + j] = dot(stand.turn[j], offset) / stand.scale + stand.start[j];
            require(std::isfinite(p[i + j]), "bad profile pose");
        }
    }
    match::raster(ctx, cam, mesh, p, depth);
    auto rgb = skin::image(skin::input_path(ctx.home, item[@"photo"]), w, h);
    D gaps;
    int first = -1, last = -1;
    for (int y = centre - radius; y <= centre + radius; y++) {
        auto index = [&](int x) { return y * w + (sign > 0 ? x : w - 1 - x); };
        int edge = 0;
        while (edge < w && !std::isfinite(depth[index(edge)]))
            edge++;
        if (edge < outside || edge == w)
            return 0;
        auto green = [&](int x) { return int(rgb[3 * index(edge - 1 - x) + 1]); };
        int lo = 255, hi = 0, sum = 0;
        for (int j = back; j < outside; j++) {
            int g = green(j);
            sum += g;
            lo = std::min(lo, g);
            hi = std::max(hi, g);
        }
        double background = double(sum) / (outside - back);
        if (background < 48 || hi - lo > 20)
            return 0;
        if (std::min(green(0), green(1)) >= .8 * background)
            continue;
        int reach = 2;
        while (reach < outside && green(reach) < .8 * background)
            reach++;
        if (reach > .65 * scale)
            return 0;
        if (reach > std::max(2., .22 * scale)) {
            if (first < 0)
                first = y;
            if (last >= 0 && y - last > 2)
                return 0;
            last = y;
            gaps.push_back(leading - (edge - reach));
        }
    }
    if (gaps.size() < 3 || last - first >= .6 * scale || first <= centre - radius + 1 ||
        last >= centre + radius - 1)
        return 0;
    std::sort(gaps.begin(), gaps.end());
    return std::clamp(gaps[gaps.size() - 2] / scale, 0., .5);
}

// Preserve the 3D upper rim through the shafts. The furthest-forward
// strands lead, with fine, shorter fibres between each pair of guards.
void lengthen(Bundle &b, double reach, const Points &lid) {
    int n = b.count();
    auto root = [&](int i) { return b.p[i * b.steps]; };
    auto delta = [&](int i) { return b.p[(i + 1) * b.steps - 1] - root(i); };
    double start = std::abs(lid.front()[0]), span = std::abs(lid.back()[0]) - start;
    if (span < 1e-6)
        return;
    std::vector<int> order;
    D height(n), along(n);
    for (int i = 0; i < n; i++) {
        order.push_back(i);
        double x = std::abs(root(i)[0]);
        along[i] = std::clamp((x - start) / span, 0., 1.);
        auto next = std::upper_bound(lid.begin(), lid.end(), x,
                                     [](double u, V p) { return u < std::abs(p[0]); });
        if (next == lid.begin() || next == lid.end()) {
            height[i] = (next == lid.begin() ? lid.front() : lid.back())[2];
        } else {
            const auto &a = *(next - 1);
            double t = (x - std::abs(a[0])) / (std::abs((*next)[0]) - std::abs(a[0]));
            height[i] = a[2] + t * ((*next)[2] - a[2]);
        }
    }
    double peak = *std::max_element(height.begin(), height.end());
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return delta(i)[1] > delta(j)[1]; });
    auto [low, high] = std::minmax_element(lid.begin(), lid.end(), [](V a, V b) { return a[2] < b[2]; });
    double spanZ = .60 * ((*high)[2] - (*low)[2]);
    B guard(n);
    D forwardRun(n);
    for (int i : order)
        if (delta(i)[1] > .20 && std::none_of(guard.begin() + std::max(0, i - 2),
                                              guard.begin() + std::min(n, i + 3), [](auto x) { return x; }))
            guard[i] = 1;
    for (int i = 0; i < n; i++) {
        double room = std::clamp(1.55 - 2.7 * std::abs(along[i] - .45), 0., 1.);
        double strength = room * std::clamp((delta(i)[1] - .10) / .16, 0., 1.);
        double fall = peak - height[i], forward = delta(i)[1];
        forwardRun[i] = forward;
        double rise = std::clamp(.80 * (-.02 - .55 * fall - delta(i)[2]), -.12, .08) * strength;
        // Different insertion heights within each clump form a fan.
        // Turn the top row up instead of pushing every tip forward.
        double u = std::clamp((spanZ - fall) / std::max(spanZ, 1e-6), 0., 1.);
        double layer = std::clamp((root(i)[2] - height[i]) / .035, 0., 1.);
        double arch = u * u * (3 - 2 * u) * std::clamp(forward / .38, 0., 1.);
        double curl = arch * strength * (guard[i] ? .03 + .44 * layer : .035 * layer);
        double extra = guard[i] ? reach * strength * (1 - .92 * layer) : 0.;
        double bend = std::min(.48 * std::max(forward, 0.), curl * curl / (2 * std::max(.18, forward + extra)));
        for (int j = 1; j < b.steps; j++) {
            double t = j / double(b.steps - 1);
            auto &point = b.p[i * b.steps + j];
            point[1] += extra * t - bend * (t * t);
            point[2] += rise * (t * (2 - t)) + curl * (t * t);
        }
        if (spanZ < 1e-6)
            b.width[i] *= 1 - .75 * std::max(extra, curl);
    }
    if (spanZ < 1e-6)
        return;
    // Preserve the arc with fewer, wider leading tips and a shorter,
    // thinner backing row. Ties follow the original insertion order.
    B leading(n);
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        double a = length(delta(i)), b = length(delta(j));
        return a == b ? i < j : a > b;
    });
    for (int i : order)
        if (guard[i] && forwardRun[i] > .26 &&
            std::none_of(leading.begin() + std::max(0, i - 4), leading.begin() + std::min(n, i + 5),
                         [](auto x) { return x; }))
            leading[i] = 1;
    for (int i = 0; i < n; ++i) {
        double u = std::clamp(1 - (peak - height[i]) / ((*high)[2] - (*low)[2]) / .8, 0., 1.);
        double strength = u * u * (3 - 2 * u) * std::clamp((forwardRun[i] - .12) / .16, 0., 1.);
        double backing = leading[i] ? 0. : strength;
        int tip = (i + 1) * b.steps - 1;
        double spare = .96 * (b.steps - 1) * std::max(0., b.p[tip][1] - b.p[tip - 1][1]);
        double shorter = std::min(.36 * backing * std::max(forwardRun[i], 0.), spare);
        for (int j = 1; j < b.steps; ++j) {
            double t = j / double(b.steps - 1);
            b.p[i * b.steps + j][1] -= shorter * t;
        }
        b.width[i] *= 1 - .57 * backing + 1.05 * leading[i] * strength;
    }
}

// A subpixel fold can sit between the depth samples used by the initial
// projection. Test the actual tube walls, including their float32 rounding.
// Move only rejected lashes towards the front camera in 0.05 mm steps. Keep
// the whole curve rigid and refuse to float the root more than 0.4 mm.
void seat_lashes(Bundles &bundles, const Stand &stand, V forward, const D &obstacles) {
    std::vector<packed::Triangle> faces;
    faces.reserve(obstacles.size() / 9);
    auto point = [&](size_t i) {
        return packed::Point{obstacles[i], obstacles[i + 1], obstacles[i + 2]};
    };
    for (size_t i = 0; i < obstacles.size(); i += 9)
        faces.push_back({point(i), point(i + 3), point(i + 6)});
    packed::Verifier solid(faces);
    int adjusted = 0;
    for (auto &b : bundles) {
        int n = b.count(), k = b.steps, vertices = n * k * 3;
        D placed(vertices), widths(n), seed(n);
        F xyz(vertices * 3), normal(vertices * 3), uv(vertices * 2), rgba(vertices * 4);
        std::vector<uint32_t> index(n * (k - 1) * 18), starts(n + 1);
        for (int i = 0; i < n; ++i) {
            starts[i + 1] = (i + 1) * k;
            widths[i] = b.width[i] * stand.scale;
        }
        for (int pass = 0;; ++pass) {
            for (size_t i = 0; i < b.p.size(); ++i) {
                auto p = stand.there(b.p[i]);
                std::copy(p.begin(), p.end(), placed.begin() + i * 3);
            }
            check(ll_strands(n, k, 0, 0, placed.data(), widths.data(), b.tint.front().data(), seed.data(),
                             xyz.data(), normal.data(), uv.data(), rgba.data(), index.data()));
            auto report = solid.inspect(xyz, index, starts);
            if (report.ok())
                break;
            require(pass < 8, "a packed lash still intersects a solid after 0.4 mm adjustment");
            if (!pass)
                adjusted += int(report.rejected);
            for (int i = 0; i < n; ++i)
                if (report.flags[i])
                    for (int j = 0; j < k; ++j)
                        b.p[i * k + j] = b.p[i * k + j] + forward * .005;
        }
    }
    std::printf("Lashes adjusted for packed clearance: %d\n", adjusted);
}

void run_lashes(const StageContext &ctx) {
    auto t = Clock::now();
    Path shape = ctx.home / "shape";
    auto stand = fitted_stand(shape);
    auto cameras = skin::json(shape / "cameras.json");
    auto cam = match::camera(cameras[@"front"]);
    Mesh mesh = match::heads("models/heads", false);
    D p = match::read_head(shape / "worn.npy", mesh.mean.size());
    require(std::all_of(p.begin(), p.end(), [](double x) { return std::isfinite(x); }),
            "non-finite worn vertex");
    event(ctx, "lashes.load", t);
    Bundles bundles;
    std::vector<Points> upper;
    Random rng(3);
    D sizes;
    for (int kind : {3, 4}) {
        t = Clock::now();
        B used(p.size() / 3);
        for (size_t i = 0; i < mesh.kinds.size(); i++)
            if (mesh.kinds[i] == kind)
                for (int j = 0; j < 3; j++)
                    used[mesh.faces[3 * i + j]] = 1;
        V ball{};
        int count = 0;
        for (size_t i = 0; i < used.size(); i++)
            if (used[i]) {
                count++;
                ball = ball + at(p, int(i));
            }
        require(count > 0, "missing eyeball");
        ball = ball / count;
        auto xy = seen(cam, ball);
        require(xy[2] > 1 && std::isfinite(xy[0]) && std::isfinite(xy[1]), "invalid eye projection");
        double size = 20. * cam.zoom / length(ball - cam.at);
        require(size >= 8 && size <= 8192, "invalid eyelid zoom");
        int w = int(size);
        Camera near = cam;
        near.zoom *= 4;
        near.width = near.height = w;
        for (int j = 0; j < 2; j++)
            near.mid[j] = w * .5 + (cam.mid[j] - xy[j]) * 4;
        D depth, weights;
        std::vector<int64_t> face;
        match::raster(ctx, near, mesh, p, depth, &face, &weights);
        for (int up : {1, -1}) {
            auto line = edge(p, mesh, face, weights, w, kind, up);
            if (up > 0)
                upper.push_back(line);
            D far(line.size());
            for (int j = 1; j < int(line.size()); j++)
                far[j] = far[j - 1] + length(line[j] - line[j - 1]);
            sizes.push_back(far.back());
            auto bundle = lashes(rng, line, far, ball, ball[0] > 0 ? 1 : -1, up);
            // Use the nearest surface within one pixel of the lash, as in
            // hair/lashes.py.
            for (auto &point : bundle.p) {
                auto sample = seen(near, point);
                int x = int(std::nearbyint(sample[0])), y = int(std::nearbyint(sample[1]));
                double first = INFINITY;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                        first = std::min(
                            first, depth[std::clamp(y + dy, 0, w - 1) * w + std::clamp(x + dx, 0, w - 1)]);
                point = point - axis(near, 2) * std::max(0., sample[2] - first + .02);
            }
            bundles.push_back(std::move(bundle));
        }
        event(ctx, "lashes.grow", t);
    }
    t = Clock::now();
    const double reach = profile(ctx, cameras, stand, mesh, bundles);
    if (reach > 0) {
        lengthen(bundles[0], reach, upper[0]);
        lengthen(bundles[2], reach, upper[1]);
    }
    event(ctx, "lashes.profile", t);
    std::printf("%s: upper lash extension %.2f mm\n", ctx.id.c_str(), 10 * reach);
    // One lash mesh is shared by all poses. Skin and eyeballs are already in
    // mesh.faces.
    D obstacles;
    auto add = [&](const auto &point) {
        // MetaHuman skin and eyes use inward winding in the exported head.
        for (size_t i = 0; i < mesh.faces.size(); i += 3)
            for (int j : {0, 2, 1}) {
                auto q = point(mesh.faces[i + j]);
                obstacles.insert(obstacles.end(), q.begin(), q.end());
            }
    };
    add([&](int i) { return stand.there(at(p, i)); });
    for (const auto &entry : std::filesystem::directory_iterator(shape)) {
        auto name = entry.path().filename().string();
        if (name.starts_with("posed_") && name.ends_with("_head.bin")) {
            auto data = skin::read_data(entry.path());
            require(data.length == p.size() * sizeof(float), "posed head size mismatch");
            const auto *v = static_cast<const float *>(data.bytes);
            add([&](int i) { return V{v[3 * i], v[3 * i + 1], v[3 * i + 2]}; });
        }
    }
    t = Clock::now();
    seat_lashes(bundles, stand, axis(cam, 2) * -1., obstacles);
    event(ctx, "lashes.clearance", t);
    auto folder = ctx.home / "hair";
    std::filesystem::create_directories(folder);
    auto path = folder / "Lashes.glb";
    std::string pending = (folder / ".lashes-XXXXXX").string();
    if (!mkdtemp(pending.data()))
        throw std::system_error(errno, std::generic_category(), "cannot stage lashes");
    auto temp = Path(pending) / "Lashes.glb";
    int count = 0;
    try {
        count = write(ctx, temp, bundles, stand, obstacles);
        std::filesystem::rename(temp, path);
    } catch (...) {
        unlink(temp.c_str());
        rmdir(pending.c_str());
        throw;
    }
    rmdir(pending.c_str());
    std::printf("%s: lashes, %d triangles; lids %.1f, %.1f, %.1f, %.1f cm long\n", ctx.id.c_str(), count,
                sizes[0], sizes[1], sizes[2], sizes[3]);
}
} // namespace
} // namespace hair
void stage_lashes(const StageContext &ctx) {
    @autoreleasepool {
        hair::run_lashes(ctx);
    }
}
