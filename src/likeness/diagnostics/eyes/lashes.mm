// Measure profile lash visibility from actual ordered triangles in the posed head frame.
#include "hair/projected.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <set>

namespace {
using namespace hair;
using Geometry = projection::Geometry;
constexpr int rings = 9, sides = 3, facesPerTube = (rings - 1) * sides * 2;
using Path9 = std::array<V, rings>;
NSString *const groups[] = {@"inside", @"middle", @"outside"};
NSString *const stages[] = {@"rim", @"root", @"shaft", @"tip"};
const cv::Vec3b colours[] = {{192, 239, 67}, {90, 200, 255}, {255, 162, 201}};

struct Groom {
    Geometry mesh;
    std::array<int, 4> rows{210, 90, 210, 90};
    std::vector<Path9> lines;
    NSString *hash;
    Groom(const Path &path, const Stand &stand) {
        auto doc = projection::add(mesh, stand, path);
        require([doc[@"meshes"] count] == 1 && [doc[@"meshes"][0][@"primitives"] count] == 1,
                "expected a single packed lash mesh");
        if (id counts = doc[@"extras"][@"lashCounts"]) {
            require([counts isKindOfClass:[NSArray class]] && [counts count] == 4,
                    "invalid packed lash row counts");
            for (int i = 0; i < 4; i++) {
                NSNumber *n = ((NSArray *)counts)[i];
                require([n isKindOfClass:[NSNumber class]] &&
                            CFGetTypeID((__bridge CFTypeRef)n) != CFBooleanGetTypeID() &&
                            !CFNumberIsFloatType((__bridge CFNumberRef)n) && n.longLongValue > 0 &&
                            n.longLongValue <= int64_t(mesh.points.size() / (rings * sides * 3)),
                        "invalid packed lash row count");
                rows[i] = n.intValue;
            }
        }
        size_t count = std::accumulate(rows.begin(), rows.end(), size_t{});
        require(mesh.points.size() == count * rings * sides * 3 &&
                    mesh.mesh.faces.size() == count * facesPerTube * 3 &&
                    std::all_of(mesh.points.begin(), mesh.points.end(),
                                [](double x) { return std::isfinite(x); }),
                "incomplete or invalid lash tubes");
        for (size_t i = 0; i < mesh.mesh.faces.size(); i++)
            require(mesh.mesh.faces[i] / (rings * sides) == int(i / (facesPerTube * 3)),
                    "unordered lash triangles");
        lines.resize(count);
        int v = 0;
        for (auto &line : lines)
            for (auto &p : line) {
                p = (at(mesh.points, v) + at(mesh.points, v + 1) + at(mesh.points, v + 2)) / 3.;
                v += 3;
            }
        auto raw = skin::read_data(path);
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(raw.bytes, CC_LONG(raw.length), digest);
        NSMutableString *hex = [NSMutableString string];
        for (auto byte : digest)
            [hex appendFormat:@"%02x", byte];
        hash = hex;
    }
};

struct Crop {
    Camera view;
    int x, y;
};
Crop frame(Camera cam, const Points &points, int scale) {
    V lo{1.e12, 1.e12, 0}, hi{-1.e12, -1.e12, 0};
    for (auto p : points) {
        auto q = seen(cam, p);
        require(q[2] > 1 && std::isfinite(q[0]) && std::isfinite(q[1]), "geometry outside camera depth");
        for (int j = 0; j < 2; j++) {
            lo[j] = std::min(lo[j], std::floor(q[j] - 1));
            hi[j] = std::max(hi[j], std::ceil(q[j] + 2));
        }
    }
    for (int j = 0; j < 2; j++) {
        lo[j] = std::max(0., lo[j]);
        hi[j] = std::min(double(j ? cam.height : cam.width), hi[j]);
        require(hi[j] > lo[j], "empty lash crop");
        cam.mid[j] = (cam.mid[j] - lo[j] + .5) * scale - .5;
    }
    require((hi[0] - lo[0]) * (hi[1] - lo[1]) * scale * scale <= 20000000, "excessively large lash crop");
    cam.width = (hi[0] - lo[0]) * scale;
    cam.height = (hi[1] - lo[1]) * scale;
    cam.zoom *= scale;
    return {cam, int(lo[0]), int(lo[1])};
}

Points rim(const StageContext &ctx, const Mesh &head, const D &p, const Camera &front, int kind) {
    Points eye;
    for (size_t i = 0; i < head.kinds.size(); i++)
        if (head.kinds[i] == kind)
            for (int j = 0; j < 3; j++)
                eye.push_back(at(p, head.faces[3 * i + j]));
    Camera cam = frame(front, eye, 4).view;
    D depth, weights;
    std::vector<int64_t> ids;
    match::raster(ctx, cam, head, p, depth, &ids, &weights);
    Points line;
    for (int x = 0; x < cam.width; x++) {
        int top = -1, count = 0;
        for (int i = x; i < int(ids.size()); i += cam.width)
            if (ids[i] >= 0 && head.kinds[ids[i]] == kind && ++count == 1)
                top = i - cam.width;
        if (count < 3 || top < 0 || ids[top] < 0 || head.kinds[ids[top]] != 0)
            continue;
        V point{};
        for (int j = 0; j < 3; j++)
            point = point + at(p, head.faces[3 * ids[top] + j]) * weights[3 * top + j];
        line.push_back(point);
    }
    require(line.size() >= 12, "too little exposed upper lid for a rim measurement");
    std::sort(line.begin(), line.end(), [](V a, V b) { return std::abs(a[0]) < std::abs(b[0]); });
    return line;
}

NSDictionary *summary(D y) {
    if (y.empty())
        return @{
            @"samples" : @0,
            @"q05" : NSNull.null,
            @"q95" : NSNull.null,
            @"spread_px" : NSNull.null,
            @"reason" : @"no visible samples"
        };
    double lo = percentile(y, .05), hi = percentile(y, .95);
    auto [a, b] = std::minmax_element(y.begin(), y.end());
    return @{
        @"samples" : @(y.size()),
        @"q05" : @(lo),
        @"q95" : @(hi),
        @"spread_px" : @(hi - lo),
        @"min_y" : @(*a),
        @"max_y" : @(*b)
    };
}
struct Section {
    std::array<D, 4> z, y;
    std::set<int> tips;
    D leading;
    NSMutableDictionary *report() {
        auto d = [NSMutableDictionary dictionary];
        d[@"hairs"] = @(z[0].size());
        for (int j = 0; j < 4; j++) {
            if (z[j].empty())
                d[stages[j]] = NSNull.null;
            else
                d[stages[j]] = @{@"z_mm" : @(10 * percentile(z[j])), @"y_px" : @(percentile(y[j]))};
        }
        d[@"visible_tips"] = @(tips.size());
        d[@"leading"] = summary(leading);
        return d;
    }
};

struct Arc {
    I region;
    Section sections[3];
    Arc(const Points &line, const Path9 *paths, int count, const Camera &cam) {
        double lo = std::abs(line.front()[0]), hi = std::abs(line.back()[0]);
        require(hi - lo >= 1e-6, "degenerate upper rim");
        D roots, x;
        for (auto p : line)
            x.push_back(p[0]);
        for (int i = 0; i < count; i++) {
            roots.push_back(paths[i][0][0]);
            double root = std::clamp(std::abs(roots.back()), lo, hi), t = (root - lo) / (hi - lo);
            int id = t < .25 ? 0 : t >= .375 && t < .625 ? 1 : t >= .75 ? 2 : -1;
            region.push_back(id);
            if (id < 0)
                continue;
            auto it = std::upper_bound(line.begin(), line.end(), root,
                                       [](double x, V p) { return x < std::abs(p[0]); });
            auto a = *(it - 1);
            if (it != line.end())
                a = a + (*it - a) * ((root - std::abs(a[0])) / (std::abs((*it)[0]) - std::abs(a[0])));
            V points[] = {a, paths[i].front(), paths[i][rings / 2], paths[i].back()};
            for (int j = 0; j < 4; j++) {
                sections[id].z[j].push_back(points[j][2]);
                sections[id].y[j].push_back(seen(cam, points[j])[1]);
            }
        }
        require(percentile(roots) * percentile(x) > 0, "packed eyes and posed lids disagree");
    }
    NSDictionary *report() {
        auto sect = [NSMutableDictionary dictionary], delta = [NSMutableDictionary dictionary];
        for (int j = 0; j < 3; j++)
            sect[groups[j]] = sections[j].report();
        for (auto key : stages) {
            id a = sect[@"inside"][key], b = sect[@"middle"][key];
            if (a == NSNull.null || b == NSNull.null)
                delta[key] = NSNull.null;
            else
                delta[key] = @{
                    @"mm" : @([b[@"z_mm"] doubleValue] - [a[@"z_mm"] doubleValue]),
                    @"px" : @([a[@"y_px"] doubleValue] - [b[@"y_px"] doubleValue])
                };
        }
        return @{@"sections" : sect, @"centre_above_inside" : delta};
    }
};

NSDictionary *continuity(const cv::Mat &visible, const cv::Mat &tips, int scale) {
    cv::Mat labels;
    B attached(cv::connectedComponents(visible, labels, 8));
    int count = 0, kept = 0;
    for (int i = 0; i < int(visible.total()); ++i)
        if (visible.data[i] && !tips.data[i])
            attached[labels.ptr<int>()[i]] = 1;
    for (int i = 0; i < int(visible.total()); ++i)
        if (tips.data[i] == 2) {
            ++count;
            kept += attached[labels.ptr<int>()[i]];
        }
    double units = scale * scale;
    id ratio = NSNull.null;
    if (count)
        ratio = @(double(kept) / count);
    return @{@"area_px2" : @(count / units), @"attached_px2" : @(kept / units), @"attached_share" : ratio};
}

struct Entry {
    NSString *label;
    NSArray *eyes;
    cv::Mat image;
};
Entry inspect(const StageContext &ctx, const Camera &cam, const Crop &crop, const D &face,
              const Points *lines, const Groom &g, int scale, NSString *label) {
    D z;
    std::vector<int64_t> ids;
    match::raster(ctx, crop.view, g.mesh.mesh, g.mesh.points, z, &ids);
    int w = crop.view.width, h = crop.view.height;
    cv::Mat image(h, w, CV_8UC3);
    auto rgb = image.ptr<cv::Vec3b>();
    for (int i = 0; i < w * h; i++) {
        if (ids[i] < 0 || z[i] >= face[i])
            ids[i] = -1;
        rgb[i] = ids[i] >= 0              ? cv::Vec3b(122, 110, 104)
                 : std::isfinite(face[i]) ? cv::Vec3b(67, 60, 56)
                                          : cv::Vec3b(28, 23, 20);
    }
    double side = cam.axes[1] > 0 ? 1 : -1;
    NSDictionary *eyes[2];
    for (int eye = 0; eye < 2; eye++) {
        int first = eye ? g.rows[0] + g.rows[1] : 0, n = g.rows[eye * 2];
        const auto &line = lines[eye];
        Arc arc(line, g.lines.data() + first, n, cam);
        double ahead = -1e12, mean = 0;
        D distances;
        for (auto p : line) {
            auto q = seen(cam, p);
            distances.push_back(q[2]);
            ahead = std::max(ahead, side * q[0]);
            mean += p[0];
        }
        ahead += .08 * std::abs(line.back()[0] - line.front()[0]) * cam.zoom / percentile(distances);
        cv::Mat visible = cv::Mat::zeros(h, w, CV_8U), tips = cv::Mat::zeros(h, w, CV_8U);
        D all, leading;
        for (int i = 0; i < w * h; i++) {
            int f = int(ids[i]) - first * facesPerTube;
            if (f < 0 || f >= n * facesPerTube)
                continue;
            visible.data[i] = 1;
            if (f % facesPerTube < facesPerTube - 4 * sides)
                continue;
            double x = (i % w + .5) / scale - .5 + crop.x, y = (i / w + .5) / scale - .5 + crop.y;
            bool forward = side * x >= ahead;
            tips.data[i] = forward ? 2 : 1;
            all.push_back(y);
            if (forward)
                leading.push_back(y);
            int owner = f / facesPerTube, k = arc.region[owner];
            rgb[i] = k < 0 ? cv::Vec3b(190, 180, 177) : colours[k];
            if (k >= 0) {
                arc.sections[k].tips.insert(owner);
                if (forward)
                    arc.sections[k].leading.push_back(y);
            }
        }
        NSMutableDictionary *record = [arc.report() mutableCopy];
        record[@"side"] = mean > 0 ? @"left" : @"right";
        record[@"depth_cm"] = @(std::accumulate(distances.begin(), distances.end(), 0.) / distances.size());
        record[@"visible"] = summary(all);
        record[@"cutoff_x_px"] = @(side * ahead);
        record[@"leading"] = summary(leading);
        record[@"continuity"] = continuity(visible, tips, scale);
        eyes[eye] = record;
    }
    if ([eyes[0][@"depth_cm"] doubleValue] > [eyes[1][@"depth_cm"] doubleValue])
        std::swap(eyes[0], eyes[1]);
    return { label, @[ eyes[0], eyes[1] ], image };
}

void sheet(const Path &out, const std::vector<Entry> &entries, NSString *error) {
    cv::Mat page(172 + 360 * std::max<size_t>(1, entries.size()), 1080, CV_8UC3, cv::Scalar(29, 26, 23));
    auto text = [&](int x, int y, NSString *s, cv::Scalar colour = cv::Scalar(240, 240, 240),
                    double size = .56) {
        std::string line = s.UTF8String;
        double width = cv::getTextSize(line, cv::FONT_HERSHEY_SIMPLEX, size, 1, nullptr).width;
        if (width > 1040 - x)
            size *= double(1040 - x) / width;
        cv::putText(page, line, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, colour, 1, cv::LINE_AA);
    };
    text(26, 41, @"Upper lash curvature", {248, 248, 248}, .84);
    text(26, 78, @"Packed profile, visible tips after occlusion by the head, eyes and all lash tubes");
    for (int j = 0; j < 3; j++)
        text(26 + j * 180, 119, groups[j], cv::Scalar(colours[j]));
    text(585, 119, @"Grey shows the remaining arcs and shafts");
    if (error)
        text(26, 190, error);
    int y = 165;
    for (auto &entry : entries) {
        text(26, y, entry.label);
        auto &img = entry.image;
        double s = std::min({1., 560. / img.cols, 284. / img.rows});
        cv::Rect rect(26, y + 18, std::max(1, cvRound(s * img.cols)), std::max(1, cvRound(s * img.rows)));
        cv::resize(img, page(rect), rect.size(), 0, 0, cv::INTER_AREA);
        int pos = y + 30;
        for (NSDictionary *eye in entry.eyes) {
            text(610, pos,
                 [NSString
                     stringWithFormat:@"%@ eye, subject %@", pos == y + 30 ? @"Near" : @"Far", eye[@"side"]]);
            text(610, pos + 27, @"Rim, root, shaft, tip rise (px)", {203, 193, 187});
            auto stats = [NSMutableString string];
            for (auto key : stages) {
                id d = eye[@"centre_above_inside"][key];
                if (d == NSNull.null)
                    [stats appendString:@"n/a    "];
                else
                    [stats appendFormat:@"%+.1f    ", [d[@"px"] doubleValue]];
            }
            text(610, pos + 53, stats);
            id spread = eye[@"leading"][@"spread_px"];
            NSString *value = spread == NSNull.null
                                  ? @"not visible"
                                  : [NSString stringWithFormat:@"%.2f px", [spread doubleValue]];
            text(610, pos + 79, [@"Leading tip p05-95 spread  " stringByAppendingString:value]);
            NSDictionary *ink = eye[@"continuity"];
            text(610, pos + 105,
                 [NSString stringWithFormat : @"Attached area  %.2f / %.2f px^2",
                  [ink[@"attached_px2"] doubleValue], [ink[@"area_px2"] doubleValue]],
                 { 203, 193, 187 });
            pos += 142;
        }
        y += 360;
    }
    require(cv::imwrite((out / "lashes.png").string(), page), "cannot save lash sheet");
}

NSDictionary *measure(const Path &home, int scale, int n, char **pairs, std::vector<Entry> &entries) {
    auto shape = home / "shape";
    auto cameras = skin::json(shape / "cameras.json");
    require(cameras[@"front"] && cameras[@"side"], "front and side cameras are required");
    auto front = match::camera(cameras[@"front"]), cam = match::camera(cameras[@"side"]);
    require(std::abs(cam.axes[1]) >= .90, "side camera is too oblique to separate the profile");
    auto stand = fitted_stand(shape);
    Mesh head = match::heads("models/heads", false);
    auto raw = skin::read_data(shape / "posed_side_head.bin");
    require(raw.length == head.mean.size() * sizeof(float), "invalid posed head size");
    D posed;
    auto xyz = static_cast<const float *>(raw.bytes);
    for (size_t i = 0; i < head.mean.size(); i += 3) {
        V p{xyz[i], xyz[i + 1], xyz[i + 2]};
        for (int j = 0; j < 3; j++) {
            double v = dot(p - stand.end, stand.turn[j]) / stand.scale + stand.start[j];
            require(std::isfinite(v), "nonfinite posed head coordinate");
            posed.push_back(v);
        }
    }
    std::vector<Groom> meshes;
    Points bounds;
    for (int i = 0; i < n; i += 2) {
        auto &g = meshes.emplace_back(pairs[i + 1], stand);
        for (size_t j = 0; j < g.mesh.points.size() / 3; j++)
            bounds.push_back(at(g.mesh.points, int(j)));
    }
    auto crop = frame(cam, bounds, scale);
    StageContext ctx{home.filename().string(), home, 0, "", [](auto &, const Timing &) {}};
    Points lines[] = {rim(ctx, head, posed, front, 3), rim(ctx, head, posed, front, 4)};
    D face;
    match::raster(ctx, crop.view, head, posed, face);
    auto results = [NSMutableDictionary dictionary];
    for (int i = 0; i < n; i += 2) {
        NSString *label = @(pairs[i]);
        require(label.length && !results[label], "comparison labels must be unique and nonempty");
        auto &g = meshes[i / 2];
        entries.push_back(inspect(ctx, cam, crop, face, lines, g, scale, label));
        results[label] = @{@"glb_sha256" : g.hash, @"eyes" : entries.back().eyes};
    }
    return @{
        @"status" : @"measured",
        @"camera" : @"side",
        @"scale" : @(scale),
        @"crop_xy" : @[ @(crop.x), @(crop.y) ],
        @"crop_size_scaled" : @[ @(crop.view.width), @(crop.view.height) ],
        @"subject_frame" : @"posed head",
        @"results" : results
    };
}
// Camera grids, anatomy, missing evidence and disconnected tip fragments.
void selfTest() {
    for (int side : {-1, 1}) {
        Camera cam{
            286, 180, 1600., {142.5, 89.5}, {100. * side, 0, 0}, match::axes(hair::pi * .5 * side, 0., 0.)};
        const Points line = {{2. * side, 1., 0.}, {3. * side, 1., .4}, {4. * side, 1., 0.}};
        auto cut = frame(cam, line, 5);
        for (auto p : line) {
            V a = seen(cam, p), b = seen(cut.view, p);
            require(std::abs(b[0] - ((a[0] - cut.x + .5) * 5 - .5)) < 1e-8 &&
                        std::abs(b[1] - ((a[1] - cut.y + .5) * 5 - .5)) < 1e-8,
                    "lash sample grid shifted");
        }
        Path9 points[3];
        for (int i = 0; i < 3; i++)
            points[i].fill(line[i]);
        for (int j = 0; j < 9; j++)
            points[1][j][2] -= .025 * j;
        Arc arc(line, points, 3, cam);
        require(arc.region == I{0, 1, 2}, "wrong anatomical section");
        NSDictionary *delta = arc.report()[@"centre_above_inside"];
        double expected[] = {4., 4., 3., 2.};
        for (int i = 0; i < 4; i++)
            require(std::abs([delta[stages[i]][@"mm"] doubleValue] - expected[i]) < 1e-8,
                    "incorrect profile rise");
        double root = [delta[@"root"][@"px"] doubleValue], shaft = [delta[@"shaft"][@"px"] doubleValue],
               tip = [delta[@"tip"][@"px"] doubleValue];
        require(root > shaft && shaft > tip && tip > 0, "projected lash arc inverted");
    }
    D seq(101);
    std::iota(seq.begin(), seq.end(), 0.);
    require(summary({})[@"spread_px"] == NSNull.null && [summary(D(10, 8.))[@"spread_px"] doubleValue] == 0 &&
                [summary(seq)[@"spread_px"] doubleValue] == 90,
            "occluded tip mistaken for zero spread");
    cv::Mat mask = cv::Mat::eye(6, 6, CV_8U);
    mask.at<uchar>(0, 4) = mask.at<uchar>(0, 5) = 1;
    cv::Mat tips = mask * 2;
    tips(cv::Rect(0, 0, 3, 3)).setTo(0);
    auto result = continuity(mask, tips, 2);
    require([result[@"area_px2"] doubleValue] == 1.25 && [result[@"attached_px2"] doubleValue] == .75 &&
                [result[@"attached_share"] doubleValue] == .6,
            "floating fragment counted as attached");
    tips.setTo(1, tips > 0);
    require(continuity(mask, tips, 2)[@"attached_share"] == NSNull.null, "invisible tips counted");
}
} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
                selfTest();
                return 0;
            }
            require(argc >= 6 && argc % 2 == 0,
                    "usage: lash_check HOME OUT SAMPLES LABEL MESH [LABEL MESH...]");
            int scale = std::stoi(argv[3]);
            require(scale >= 1 && scale <= 12, "invalid supersampling");
            Path out = argv[2];
            require(std::filesystem::create_directories(out), "expected a fresh output directory");
            std::vector<Entry> entries;
            NSDictionary *report;
            try {
                report = measure(argv[1], scale, argc - 4, argv + 4, entries);
            } catch (const std::exception &e) {
                entries.clear();
                report = @{@"status" : @"unavailable", @"reason" : @(e.what())};
            }
            NSData *data = [NSJSONSerialization dataWithJSONObject:report
                                                           options:NSJSONWritingPrettyPrinted
                                                             error:nil];
            require(data && [data writeToFile:@((out / "measurements.json").c_str()) atomically:YES],
                    "cannot write lash measurements");
            sheet(out, entries, report[@"reason"]);
            if (entries.empty())
                fprintf(stderr, "%s\n", [report[@"reason"] UTF8String]);
            return entries.empty() ? 2 : 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
}
