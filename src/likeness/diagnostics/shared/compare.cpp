// Compare fixed anatomical regions of two renders against the measured photo.
#include "core/images.hpp"
#include <chrono>
#include <iostream>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
namespace fs = std::filesystem;
using Boxes = std::map<std::string, cv::Rect>;
using P = cv::Point2d;

struct Bounds {
    P lo{1e12, 1e12}, hi{-1e12, -1e12};
    double x = 0;
    double width() const { return hi.x - lo.x; }
    void add(P p) {
        lo.x = std::min(lo.x, p.x);
        lo.y = std::min(lo.y, p.y);
        hi.x = std::max(hi.x, p.x);
        hi.y = std::max(hi.y, p.y);
    }
    Bounds(NSArray *at, NSUInteger start = 0, NSUInteger end = 0) {
        if (!end)
            end = at.count;
        require([at isKindOfClass:NSArray.class] && end <= at.count && end > start,
                "missing measured landmarks");
        for (NSUInteger i = start; i < end; ++i) {
            NSArray *a = at[i];
            require([a isKindOfClass:NSArray.class] && a.count >= 2, "malformed measured landmark");
            P p{[a[0] doubleValue], [a[1] doubleValue]};
            require(std::isfinite(p.x) && std::isfinite(p.y), "nonfinite landmark");
            add(p);
            x += p.x;
        }
        x /= end - start;
    }
};

Boxes regions(cv::Size size, NSDictionary *places) {
    Boxes result{{"full", cv::Rect({}, size)}};
    auto add = [&](std::string key, P a, P b, double margin = 0.) {
        int x0 = std::max(0., std::floor(std::min(a.x, b.x) - margin));
        int y0 = std::max(0., std::floor(std::min(a.y, b.y) - margin));
        int x1 = std::min(double(size.width), std::ceil(std::max(a.x, b.x) + margin));
        int y1 = std::min(double(size.height), std::ceil(std::max(a.y, b.y) + margin));
        if (x1 > x0 && y1 > y0)
            result[key] = {x0, y0, x1 - x0, y1 - y0};
    };
    for (NSString *key in @[ @"hairline", @"outline_hair" ])
        if (places[key]) {
            Bounds b(places[key][@"at"]);
            add(key.UTF8String, b.lo, b.hi, .12 * b.width());
        }
    if (places[@"marks"]) {
        NSArray *m = places[@"marks"][@"at"];
        Bounds chin(m, 4, 9), other(m, 20, 25);
        chin.add(other.lo);
        chin.add(other.hi);
        chin.add(Bounds(m, 0, 1).lo);
        add("chin", chin.lo, chin.hi, .2 * chin.width());
        Bounds lids[] = {Bounds(m, 33, 43), Bounds(m, 87, 97)};
        Bounds brows[] = {Bounds(m, 43, 52), Bounds(m, 97, 106)};
        // The image ordering of lids and brows is independent of anatomical left.
        for (auto pair : {lids, brows})
            if (pair[0].x > pair[1].x)
                std::swap(pair[0], pair[1]);
        for (int i = 0; i < 2; ++i) {
            auto eye = lids[i];
            eye.add(brows[i].lo);
            eye.add(brows[i].hi);
            add("eye_brow_" + std::to_string(i), eye.lo, eye.hi, .35 * lids[i].width());
        }
    }
    for (NSString *key in @[ @"ear_l", @"ear_r" ])
        if (places[key]) {
            std::string name = key.UTF8String;
            Bounds ear(places[key][@"at"]);
            double h = ear.hi.y - ear.lo.y;
            if (h <= 0)
                continue;
            add(name, ear.lo, ear.hi, .55 * h);
            if (places[@"nose"]) {
                P mid = (ear.lo + ear.hi) * .5;
                double nose = Bounds(places[@"nose"][@"at"]).x;
                double sign = (nose > mid.x) - (nose < mid.x);
                add(name + "_temple", mid + P(sign, -1.1) * h, mid);
                if (std::abs(nose-mid.x)>h)
                    add(name+"_bun_gap",mid+P(-sign*1.68,.26)*h,mid+P(-sign*.32,1.31)*h);
                add(name + "_nape", mid + P(0, .25) * h, mid + P(-sign, 1.55) * h);
            }
        }
    return result;
}

cv::Mat at_size(cv::Mat image, cv::Size size) {
    double sx = double(image.cols) / size.width, sy = double(image.rows) / size.height;
    require(!image.empty() && sx >= 1 && std::abs(sx - sy) <= 1e-8 + 1e-5 * sy,
            "expected a full-size or larger capture with matching framing");
    if (image.size() != size)
        cv::resize(image, image, size, 0., 0., cv::INTER_AREA);
    return image;
}

cv::Mat capture(const fs::path &dir, std::string view, cv::Size size) {
    for (auto file : {view + ".png", "render_" + view + ".png"}) {
        auto path = dir / file;
        if (fs::is_regular_file(path))
            return at_size(cv::imread(path.string(), cv::IMREAD_COLOR), size);
    }
    throw std::runtime_error("missing " + view + " capture in " + dir.string());
}

double error(const cv::Mat &ref, const cv::Mat &other) {
    return cv::norm(ref, other, cv::NORM_L1) / (3. * ref.total());
}

void sheet(const fs::path &path, const cv::Mat (&frames)[3], cv::Rect box, const std::string &engine) {
    int high = std::max(28, box.height / 18);
    cv::Mat page(high + box.height, 3 * box.width + 12, CV_8UC3, cv::Scalar::all(20));
    std::string titles[] = {"Reference Image", engine + " before", engine + " after"};
    for (int i = 0; i < 3; ++i) {
        int x = i * (box.width + 6);
        frames[i](box).copyTo(page(cv::Rect(x, high, box.width, box.height)));
        constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
        int base;
        auto text = cv::getTextSize(titles[i], font, 1., 1, &base);
        double scale = std::max(.05, std::min(.48 * high / text.height, double(box.width - 12) / text.width));
        text = cv::getTextSize(titles[i], font, scale, 1, &base);
        cv::putText(page, titles[i], {x + (box.width - text.width) / 2, (high + text.height) / 2}, font,
                    scale, cv::Scalar::all(255), 1, cv::LINE_AA);
    }
    require(cv::imwrite(path.string(), page), "saving comparison failed");
}

void self_test() {
    for (int sign : {1, -1}) {
        auto places = @{
            @"ear_l" : @{@"at" : @[ @[ @40, @10 ], @[ @60, @50 ] ]},
            @"nose" : @{@"at" : @[ @[ @(50 + 40 * sign), @35 ] ]}
        };
        auto b = regions({100, 80}, places);
        require(b.at("ear_l_temple") == cv::Rect(sign > 0 ? 50 : 10, 0, 40, 30), "incorrect temple");
        require(b.at("ear_l_nape") == cv::Rect(sign > 0 ? 10 : 50, 40, 40, 40), "incorrect nape");
    }
    require(regions({100, 80}, @{}).size() == 1, "missing features should leave the full image");
    cv::Mat white(80, 128, CV_8UC3, cv::Scalar::all(255));
    cv::Mat black(160, 256, CV_8UC3, cv::Scalar::all(0));
    require(error(white, at_size(black, white.size())) == 255 && error(white, white) == 0,
            "incorrect RGB error");
    bool rejected = false;
    try {
        at_size(white, {128, 64});
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "accepted a mismatched aspect ratio");
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        // Keep Unreal OpenCV out of processes that already loaded a different OpenCV via cv2.
        if (argc == 7 && std::string_view(argv[1]) == "--resize") {
            int w = std::stoi(argv[2]), h = std::stoi(argv[3]), channels = std::stoi(argv[4]);
            cv::Size size(std::stoi(argv[5]), std::stoi(argv[6]));
            require(w > 0 && h > 0 && channels >= 1 && channels <= 4 && size.width > 0 && size.height > 0,
                    "invalid resize dimensions");
            cv::Mat image(h, w, CV_8UC(channels));
            require(
                bool(std::cin.read(reinterpret_cast<char *>(image.data), image.total() * image.elemSize())),
                "truncated image");
            auto reduced = at_size(image, size);
            require(bool(std::cout.write(reinterpret_cast<char *>(reduced.data),
                                         reduced.total() * reduced.elemSize())),
                    "resize write failed");
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        require(argc == 6, "usage: compare_check HOME BEFORE AFTER OUT ENGINE");
        auto start = std::chrono::steady_clock::now();
        fs::path home(argv[1]), out(argv[4]);
        auto photos = skin::photos(home);
        require(fs::create_directories(out), "choose a new output directory");
        cv::FileStorage report((out / "rgb_mae.json").string(), cv::FileStorage::WRITE);
        require(report.isOpened(), "cannot write report");
        for (NSString *key in photos) {
            NSDictionary *row = photos[key];
            std::string view = key.UTF8String;
            require(!view.empty() && fs::path(view).filename() == view, "invalid measured view");
            cv::Size size([row[@"size"][0] intValue], [row[@"size"][1] intValue]);
            require(size.width > 0 && size.height > 0, "missing measured photo dimensions");
            auto bytes = skin::image(skin::input_path(home, row[@"photo"]), size.width, size.height);
            cv::Mat frames[] = {cv::Mat(), capture(argv[2], view, size), capture(argv[3], view, size)};
            cv::cvtColor(cv::Mat(size, CV_8UC3, bytes.data()), frames[0], cv::COLOR_RGB2BGR);
            report << view << "{";
            for (auto &[name, box] : regions(size, row[@"places"])) {
                sheet(out / (view + "_" + name + ".png"), frames, box, argv[5]);
                report << name << "{"
                       << "box"
                       << "[" << box.x << box.y << box.br().x << box.br().y << "]"
                       << "before" << error(frames[0](box), frames[1](box)) << "after"
                       << error(frames[0](box), frames[2](box)) << "}";
            }
            report << "}";
        }
        report.release();
        std::cout << "compare.cpu "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " s\n";
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
