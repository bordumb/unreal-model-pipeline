// Project exported tubes into the fitted cameras to distinguish relief from lost coverage.
#include "hair/layers.hpp"
#include "hair/projected.hpp"
#include "photos/fringe.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace hair;
using namespace cv;
namespace fs = std::filesystem;
using projection::Maps;
using projection::project_mesh;

// Fixed photo support around the visible ear, independent of the tested meshes.
Mat temple(const Ground &g, const Photo &v, bool extension = false) {
    Mat zone = Mat::zeros(v.h, v.w, CV_8U);
    size_t j = &v - g.views.data();
    for (const auto &ear : g.ears) {
        if (ear.empty() || ear.front()[0] * v.cam.at[0] <= 0)
            continue;
        double low = INFINITY, high = -INFINITY, ahead = -INFINITY;
        for (auto p : ear) {
            low = std::min(low, p[2]);
            high = std::max(high, p[2]);
            ahead = std::max(ahead, p[1]);
        }
        double h = high - low;
        std::vector<cv::Point> points;
        for (size_t i = 0; i < g.p.size(); i++) {
            V p = g.p[i];
            if (p[0] * v.cam.at[0] <= 0 || p[1] < ahead - .09 * h || p[1] > ahead + .72 * h ||
                p[2] < high - .49 * h || p[2] > high + .69 * h)
                continue;
            V q = v.at(g.held[j].first[i]);
            if (v.read(v.far, q, 1e5) < q[2] - .3)
                continue;
            points.emplace_back(cvRound(q[0]), cvRound(q[1]));
        }
        if (points.size() < 3)
            continue;
        std::vector<cv::Point> hull;
        convexHull(points, hull);
        fillConvexPoly(zone, hull, 255);
    }
    Mat region = zone & (v.clear != 0) & (v.hair != 0) & (v.cover > .60);
    if (!extension)
        return region;
    Mat adjacent;
    distanceTransform(region == 0, adjacent, DIST_L2, 5);
    return (adjacent < 1.85 * v.near) & (v.hair == 0) & (v.clear != 0) & (v.cover > .60);
}

// Which part of a sideburn can actually be reached by a candidate root?
void temple_map(const Ground &g, const Photo &v, const Mat &gaps, const Mat &coverage, const Path &out) {
    auto zone = temple(g, v);
    if (!countNonZero(zone))
        return;
    cv::Rect roi = boundingRect(zone);
    int pad = cvRound(4.3 * v.near);
    roi = (roi + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect(0, 0, v.w, v.h);
    Mat sheet(roi.height + 42, roi.width * 4 + 40, CV_8UC3, Scalar(29, 25, 23));
    auto panel = [&](int i, const Mat &img, std::string title) {
        int x = 8 + i * (roi.width + 8);
        img(roi).copyTo(sheet(cv::Rect(x, 34, roi.width, roi.height)));
        putText(sheet, title, {x, 22}, FONT_HERSHEY_SIMPLEX, .39, {240, 240, 240}, 1, LINE_AA);
    };
    Mat photo(v.h, v.w, CV_8UC3), support(v.h, v.w, CV_8UC3);
    auto observed = temple_support(v.hair, v.clear, v.cover, gaps, v.near);
    for (int y = 0; y < v.h; y++)
        for (int x = 0; x < v.w; x++) {
            V colour = v.colour.at<V>(y, x);
            for (int k = 0; k < 3; k++)
                photo.at<Vec3b>(y, x)[k] = saturate_cast<uchar>(255 * std::pow(colour[2 - k], 1. / 2.2));
            uchar m = saturate_cast<uchar>(255 * observed.at<double>(y, x));
            support.at<Vec3b>(y, x) = !v.clear.at<uchar>(y, x)      ? Vec3b(15, 30, 190)
                                      : gaps.at<double>(y, x) > .02 ? Vec3b(20, 165, 230)
                                      : !v.hair.at<uchar>(y, x)     ? Vec3b(m, m * 3 / 4, m / 3)
                                                                    : Vec3b(m, m, m);
        }
    panel(0, photo, "Profile");
    panel(1, support, "Extension in cyan");
    Mat roots = photo * .25;
    const auto &front = g.views.front();
    size_t j = &v - g.views.data();
    for (size_t i = 0; i < g.p.size(); i++) {
        if (g.p[i][0] * v.cam.at[0] <= 0 || g.n[i][0] * g.p[i][0] < .5 * std::abs(g.p[i][0]))
            continue;
        auto a = g.held[j].first[i];
        if (v.sees(a, g.held[j].second[i], .16) <= 0)
            continue;
        V q = v.at(a), f = front.at(g.held.front().first[i]);
        bool blocked = f[2] < front.read(front.far, f, 1e5) + .03 && front.read(front.empty, f, 1.) > .09;
        circle(roots, {cvRound(q[0]), cvRound(q[1])}, 1, blocked ? Scalar(10, 40, 255) : Scalar(100, 236, 30),
               -1);
    }
    panel(2, roots, "Roots / red front");
    Mat mask, grey;
    coverage.convertTo(mask, CV_8U, 255);
    cvtColor(mask, grey, COLOR_GRAY2BGR);
    panel(3, grey, "Exported coverage");
    require(imwrite((out / "temple.png").string(), sheet), "cannot save temple map");
    Mat contrast;
    auto silver = silver_support(v.colour, v.hair, v.clear, gaps, v.near, &contrast);
    Mat light, estimate, evidence;
    sheet.setTo(Scalar(29, 25, 23));
    contrast.convertTo(light, CV_8U, 95, 127);
    applyColorMap(light, estimate, COLORMAP_COOL);
    photo.copyTo(evidence);
    for (int y = 0; y < v.h; y++)
        for (int x = 0; x < v.w; x++) {
            double confidence = silver.at<double>(y, x);
            auto &p = evidence.at<Vec3b>(y, x);
            p = p * (1. - .7 * confidence) + Vec3b(245, 230, 20) * (.7 * confidence);
        }
    panel(0, photo, "Source");
    panel(1, estimate, "Pink = brighter");
    panel(2, evidence, "Silver evidence");
    panel(3, grey, "Actual coverage");
    require(imwrite((out / "silver.png").string(), sheet), "cannot save silver map");
}

// Measure two physical frequency bands on a common, photo-defined set of pixels.
Mat contrast(const Mat &frame, double px, bool fine) {
    Mat lab, light, small, large;
    frame.convertTo(lab, CV_32F, 1. / 255);
    cvtColor(lab, lab, COLOR_BGR2Lab);
    extractChannel(lab, light, 0);
    GaussianBlur(light, small, {}, px * (fine ? .028 : .08));
    GaussianBlur(light, large, {}, px * (fine ? .068 : .36));
    return small - large;
}
// Use one fixed outline for both exports and both images. Include the
// background immediately outside the scalp so a thinning halo is measurable.
struct Upper {
    Mat rim, halo, locks;
    cv::Rect box;
    Upper(const Ground &g, const Photo &v, const Layers &field) {
        int bottom = std::clamp(cvRound(crown_limit(g, v)), 0, v.h);
        Mat upper = Mat::zeros(v.h, v.w, CV_8U);
        upper.rowRange(0, bottom).setTo(255);
        Mat near;
        dilate(v.hair, near, round_(1., v.near));
        upper &= (near != 0);
        Mat d = beyond(hair::outline(v), v.near);
        rim = upper & (d < -.13) & (d > -.78) & (v.hair != 0);
        halo = upper & (d > .13) & (d < .78);
        locks = upper & (field.id != 0);
        box = boundingRect(upper);
    }
};
// Foundation sometimes parses the long form of a JSON coordinate as
// NSDecimalNumber, while delivery writes the shortest round-trippable double.
// Compare the numbers consumed by the projector, retaining all keys and axes.
bool same_camera(id a, id b) {
    if ([a isKindOfClass:NSNumber.class] && [b isKindOfClass:NSNumber.class]) {
        double x = [a doubleValue], y = [b doubleValue];
        return std::isfinite(x) && std::isfinite(y) &&
               (x == y || std::nextafter(x, y) == y);
    }
    if ([a isKindOfClass:NSArray.class] && [b isKindOfClass:NSArray.class]) {
        NSArray *lhs = a, *rhs = b;
        if (lhs.count != rhs.count)
            return false;
        for (NSUInteger i = 0; i < lhs.count; ++i)
            if (!same_camera(lhs[i], rhs[i]))
                return false;
        return true;
    }
    if ([a isKindOfClass:NSDictionary.class] && [b isKindOfClass:NSDictionary.class]) {
        NSDictionary *lhs = a, *rhs = b;
        if (lhs.count != rhs.count)
            return false;
        for (NSString *key in lhs)
            if (!rhs[key] || !same_camera(lhs[key], rhs[key]))
                return false;
        return true;
    }
    return [a isEqual:b];
}

void reviews(const Ground &g, const Path &a, const Path &b, const Path &out) {
    auto controls = skin::json(a / "cameras.json"), tests = skin::json(b / "cameras.json");
    require([controls isEqual:tests], "reviews use different cameras");
    auto fitted = skin::json(g.ctx.home / "shape" / "cameras.json");
    auto pages = skin::photos(g.ctx.home);
    auto original = skin::json(a / "manifest.json"), candidate = skin::json(b / "manifest.json");
    require([original[@"sources"] isEqual:candidate[@"sources"]] &&
                [original[@"character"] isEqual:candidate[@"character"]] &&
                [original[@"character"] isEqual:@(g.ctx.id.c_str())] &&
                [original[@"times"] isEqual:candidate[@"times"]],
            "wrong review pair");
    FileStorage stats((out / "reviews.json").string(), FileStorage::WRITE);
    require(stats.isOpened(), "cannot create comparison");
    for (const auto &v : g.views) {
        std::string tag = v.name == "side" ? "profile" : "front";
        auto frame = [&](Path review, std::string name) {
            auto path = review / "images" / tag / (name + ".png");
            Mat image = imread(path.string(), IMREAD_UNCHANGED);
            require(image.type() == CV_8UC3 && image.size() == v.hair.size(), "wrong studio grid");
            return image;
        };
        Mat source = frame(a, "original"), before = frame(a, "studio"), after = frame(b, "studio");
        require(norm(source, frame(b, "original"), NORM_INF) == 0, "review references differ");
        auto key = @(v.name.c_str());
        require(same_camera(fitted[key], controls[@(tag.c_str())]), "working camera differs from review");
        auto pixels = skin::image(skin::input_path(g.ctx.home, pages[key][@"photo"]), v.w, v.h);
        Mat matched;
        cvtColor(Mat(v.h, v.w, CV_8UC3, pixels.data()), matched, COLOR_RGB2BGR);
        require(norm(matched, source, NORM_INF) == 0, "working image differs from reference");
        auto gaps = photo::split(g.ctx, v, g.tone).openings;
        Mat dense = v.hair & v.clear & (v.cover > .90) & (gaps < .02);
        auto field = measure_layers(v.colour, v.grain, dense, v.near);
        Mat inside;
        distanceTransform(dense, inside, DIST_L2, 5);
        auto roi = boundingRect(v.hair);
        require(roi.area() > 0, "no reference hair");
        Mat sheet(roi.height + 48, roi.width * 3 + 32, CV_8UC3, Scalar(29, 25, 23));
        auto panel = [&](int i, const Mat &image, std::string label) {
            int x = 8 + i * (roi.width + 8);
            image(roi).copyTo(sheet(cv::Rect(x, 34, roi.width, roi.height)));
            putText(sheet, label, {x, 23}, FONT_HERSHEY_SIMPLEX, .50, {240, 240, 240}, 1, LINE_AA);
        };
        panel(0, source, tag + "  /  Original");
        panel(1, before, "Unreal Studio  /  " + a.filename().string());
        panel(2, after, "Unreal Studio  /  " + b.filename().string());
        require(imwrite((out / (tag + ".png")).string(), sheet), "cannot save matched panels");
        stats << tag << "{";
        Upper crown(g, v, field);
        if (crown.box.area()) {
            int width = crown.box.width, height = crown.box.height;
            Mat strip(height + 44, width * 3 + 32, CV_8UC3, Scalar(29, 25, 23));
            int index = 0;
            for (auto &img : {source, before, after}) {
                int x = 8 + index * (width + 8);
                img(crown.box).copyTo(strip(cv::Rect(x, 34, width, height)));
                putText(strip,
                        index == 0 ? "Original" : "Studio / " + (index == 1 ? a : b).filename().string(),
                        {x, 22}, FONT_HERSHEY_SIMPLEX, .54, {230, 230, 230}, 1, LINE_AA);
                ++index;
            }
            require(imwrite((out / (tag + "-crown.png")).string(), strip), "cannot save crown panel");
        }
        auto rim_error = [&](std::string key, Mat mask) {
            stats << key << "{"
                  << "pixels" << countNonZero(mask);
            if (countNonZero(mask)) {
                auto error = [&](const Mat &img) {
                    return norm(source, img, NORM_L1, mask) / (3. * countNonZero(mask));
                };
                stats << "before_mae" << error(before) << "after_mae" << error(after);
            }
            stats << "}";
        };
        rim_error("rim", crown.rim);
        rim_error("halo", crown.halo);
        if (v.name == "side") {
            auto core = temple(g, v), edge = temple(g, v, true);
            auto box = boundingRect(core | edge);
            if (box.area()) {
                int pad = cvRound(1.65 * v.near);
                box = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect(0, 0, v.w, v.h);
                int zoom = std::clamp(500 / box.width, 1, 4);
                int w = box.width * zoom, h = box.height * zoom;
                Mat crops(h + 45, 3 * w + 32, CV_8UC3, Scalar(29, 25, 23));
                auto crop = [&](int i, Path dir, std::string label) {
                    auto file = dir / "images" / tag / "studio_large.png";
                    auto image = i && fs::exists(file) ? imread(file.string(), IMREAD_COLOR)
                                 : i == 1              ? before
                                 : i == 2              ? after
                                                       : source;
                    int scale = image.cols / v.w;
                    require(scale > 0 && image.cols == scale * v.w && image.rows == scale * v.h,
                            "unexpected review dimensions");
                    int x = 8 + i * (w + 8);
                    resize(
                        image(cv::Rect(box.x * scale, box.y * scale, box.width * scale, box.height * scale)),
                        crops(cv::Rect(x, 34, w, h)), {w, h}, 0, 0, scale >= zoom ? INTER_AREA : INTER_CUBIC);
                    putText(crops, label, {x, 22}, FONT_HERSHEY_SIMPLEX, .53, {240, 240, 240}, 1, LINE_AA);
                };
                crop(0, a, "Original");
                crop(1, a, "Studio / " + a.filename().string());
                crop(2, b, "Studio / " + b.filename().string());
                require(imwrite((out / "sideburn.png").string(), crops), "cannot save temple review");
                for (auto key : {"core", "edge"}) {
                    auto mask = std::string_view(key) == "core" ? core : edge;
                    stats << key << "{"
                          << "pixels" << countNonZero(mask);
                    if (countNonZero(mask)) {
                        auto light = [&](Mat rgb) {
                            Mat l;
                            cvtColor(rgb, l, COLOR_BGR2GRAY);
                            return mean(l, mask)[0];
                        };
                        stats << "original" << light(source) << "before" << light(before) << "after"
                              << light(after);
                    }
                    stats << "}";
                }
            }
        }
        for (bool fine : {false, true}) {
            Mat target = contrast(source, v.near, fine), old = contrast(before, v.near, fine),
                now = contrast(after, v.near, fine);
            stats << (fine ? "detail" : "locks") << "{";
            auto compare = [&](std::string name, Mat mask) {
                int n = countNonZero(mask);
                stats << name << "{"
                      << "pixels" << n;
                if (n > 1) {
                    auto rms = [&](const Mat &m) { return norm(m, NORM_L2, mask) / std::sqrt(n); };
                    stats << "photo_rms" << rms(target);
                    auto score = [&](std::string key, const Mat &m) {
                        Mat x = target - mean(target, mask)[0], y = m - mean(m, mask)[0];
                        double dev = rms(x) * rms(y);
                        stats << key << "{"
                              << "rms" << rms(m) << "mae" << norm(target, m, NORM_L1, mask) / n;
                        if (dev > 1e-8)
                            stats << "correlation" << mean(x.mul(y), mask)[0] / dev;
                        stats << "}";
                    };
                    score("before", old);
                    score("after", now);
                }
                stats << "}";
            };
            compare("interior", inside > .55 * v.near);
            compare("sections", field.id != 0);
            compare("crown", crown.locks);
            if (v.name == "side") {
                compare("temple", temple(g, v));
                compare("temple_edge", temple(g, v, true));
            }
            stats << "}";
        }
        stats << "}";
    }
}
// Matched photo and raw Studio captures, before a release has been allocated.
void captures(const Ground &g, const Path &a, const Path &b, const Path &out) {
    FileStorage stats((out / "capture.json").string(), FileStorage::WRITE);
    auto pages = skin::photos(g.ctx.home);
    for (const auto &v : g.views) {
        auto key = @(v.name.c_str());
        auto pixels = skin::image(skin::input_path(g.ctx.home, pages[key][@"photo"]), v.w, v.h);
        Mat ref;
        cvtColor(Mat(v.h, v.w, CV_8UC3, pixels.data()), ref, COLOR_RGB2BGR);
        auto frame = [&](Path root) {
            auto file = root / ("render_" + v.name + ".png");
            if (!fs::exists(file))
                file = root / "images" / (v.name == "side" ? "profile" : "front") / "studio.png";
            Mat image = imread(file.string(), IMREAD_COLOR);
            require(!image.empty() && image.rows % v.h == 0 && image.cols * v.h == image.rows * v.w,
                    "invalid studio image grid");
            resize(image, image, v.hair.size(), 0, 0, INTER_AREA);
            return image;
        };
        Mat before = frame(a), after = frame(b);
        Upper upper(g, v, Layers{{}, {}, {}, Mat::zeros(v.h, v.w, CV_32S)});
        stats << v.name << "{";
        auto region = [&](std::string name, Mat mask, int pad) {
            mask = mask != 0;
            if (!countNonZero(mask))
                return;
            stats << name << "{";
            int j = 0;
            auto rect = boundingRect(mask);
            rect = (rect + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect(0, 0, v.w, v.h);
            Mat sheet(rect.height + 40, 3 * rect.width + 32, CV_8UC3, Scalar(29, 25, 23));
            for (auto &m : {ref, before, after}) {
                int x = 8 + j * (rect.width + 8);
                Mat gray, diff;
                cvtColor(m, gray, COLOR_BGR2GRAY);
                absdiff(m, ref, diff);
                auto e = mean(diff, mask);
                stats << (j == 0   ? "photo"
                          : j == 1 ? "before"
                                   : "after")
                      << "{"
                      << "gray" << mean(gray, mask)[0] << "mae" << (e[0] + e[1] + e[2]) / 3 << "}";
                m(rect).copyTo(sheet(cv::Rect(x, 32, rect.width, rect.height)));
                putText(sheet,
                        j == 0   ? "Original"
                        : j == 1 ? "Previous Studio"
                                 : "New Studio",
                        {x, 21}, FONT_HERSHEY_SIMPLEX, .45, {245, 245, 245}, 1, LINE_AA);
                ++j;
            }
            stats << "}";
            require(imwrite((out / (v.name + "-" + name + ".png")).string(), sheet),
                    "cannot write studio crop");
        };
        region("hair", v.hair & (v.cover > .92), 12);
        region("rim", upper.rim, cvRound(1.4 * v.near));
        if (v.name == "side")
            region("temple", temple(g, v) | temple(g, v, true), cvRound(2.2 * v.near));
        stats << "}";
    }
}
void measure(const StageContext &ctx, const Ground &g, const Stand &stand, const Path &a, const Path &b,
             const Path &out) {
    FileStorage stats((out / "packed.json").string(), FileStorage::WRITE);
    require(stats.isOpened(), "cannot write report");
    for (const auto &v : g.views) {
        auto gaps = photo::split(ctx, v, g.tone).openings;
        Mat dense = v.hair & v.clear & (v.cover > .90) & (gaps < .02);
        auto field = measure_layers(v.colour, v.grain, dense, v.near);
        Mat lines = Mat::zeros(v.h, v.w, CV_8U);
        for (const auto &s : field.major)
            polylines(lines, s.path, false, 255, std::max(2, cvRound(.15 * v.near)));
        Maps old = project_mesh(ctx, v, stand, a), now = project_mesh(ctx, v, stand, b);
        if (v.name == "side")
            temple_map(g, v, gaps, now.cover, out);
        Mat common = (old.cover > .0) & (now.cover > .0);
        Mat change = now.depth - old.depth;
        change.setTo(0, ~common);
        stats << v.name << "{";
        auto report = [&](std::string label, Mat mask) {
            mask = mask != 0;
            stats << label << "{"
                  << "pixels" << countNonZero(mask);
            if (countNonZero(mask)) {
                stats << "before" << mean(old.cover, mask)[0] << "after" << mean(now.cover, mask)[0]
                      << "lost_fraction" << mean(cv::max(old.cover - now.cover, 0), mask)[0] << "lost_all"
                      << countNonZero(mask & (old.cover > .5) & (now.cover == 0)) << "joint_pixels"
                      << countNonZero(mask & common);
                if (countNonZero(mask & common))
                    stats << "depth_change_mm" << 10 * mean(change, mask & common)[0];
            }
            stats << "}";
        };
        Upper crown(g, v, field);
        report("rim", crown.rim);
        report("halo", crown.halo);
        report("crown", crown.locks);
        report("dense", dense);
        report("grooves", lines & (dense != 0));
        report("sections", field.id != 0);
        report("skin_evidence", gaps > .02);
        if (v.name == "side") {
            report("temple", temple(g, v));
            report("temple_edge", temple(g, v, true));
        }
        stats << "}";
        auto roi = boundingRect(v.hair);
        require(roi.area() > 0, "no reference hair");
        Mat sheet(roi.height + 48, roi.width * 3 + 32, CV_8UC3, Scalar(29, 25, 23));
        auto panel = [&](int j, const Mat &gray, std::string label) {
            Mat codes, colour;
            gray(roi).convertTo(codes, CV_8U, 255);
            if (j == 2)
                applyColorMap(codes, colour, COLORMAP_INFERNO);
            else
                cvtColor(codes, colour, COLOR_GRAY2BGR);
            int x = 8 + j * (roi.width + 8);
            colour.copyTo(sheet(cv::Rect(x, 34, roi.width, roi.height)));
            putText(sheet, label, {x, 23}, FONT_HERSHEY_SIMPLEX, .46, {232, 232, 232}, 1, LINE_AA);
        };
        panel(0, old.cover, "Control / fibre coverage");
        panel(1, now.cover, "Candidate / fibre coverage");
        panel(2, cv::max(change, 0) * 5, "Recess / 0 to 2 mm, overlapping fibres");
        require(imwrite((out / (v.name + "-packed.png")).string(), sheet), "cannot save packed map");
    }
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        if (argc == 2 && std::string_view(argv[1]) == "--camera-test") {
            NSDictionary *a = @{@"at": @[@1., @2., @3.], @"size": @[@864, @1152]};
            require(same_camera(a, @{@"at": @[@1., @(std::nextafter(2., 3.)), @3.], @"size": @[@864, @1152]}),
                    "lost equivalent camera");
            require(!same_camera(a, @{@"at": @[@1., @2.00000001, @3.], @"size": @[@864, @1152]}) &&
                    !same_camera(a, @{@"at": @[@1., @2., @3.]}) &&
                    !same_camera(a, @{@"at": @[@1., @2., @3.], @"size": @[@1152, @864]}),
                    "accepted a different camera");
            return 0;
        }
        bool pictures = argc == 6 && std::string_view(argv[5]) == "--reviews";
        bool raw = argc == 6 && std::string_view(argv[5]) == "--captures";
        require(argc == 5 || pictures || raw, "usage: lock_check HOME OLD NEW OUTPUT [--reviews|--captures]");
        Path home = fs::canonical(argv[1]), out = fs::weakly_canonical(fs::absolute(argv[4]));
        require(!fs::exists(out) && *out.lexically_relative(fs::canonical("out")).begin() != "..",
                "choose fresh output under out/");
        StageContext ctx{home.filename().string(), home, 0, "", [](auto &name, const Timing &t) {
                             std::cout << name << " " << t.elapsed_ns * 1e-6 << " ms\n";
                         }};
        Ground ground(ctx, true);
        require(fs::create_directories(out), "existing output");
        if (raw)
            captures(ground, argv[2], argv[3], out);
        else if (pictures)
            reviews(ground, argv[2], argv[3], out);
        else
            measure(ctx, ground, fitted_stand(home / "shape"), argv[2], argv[3], out);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
