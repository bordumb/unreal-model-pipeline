// Compare two real Studio captures within the same photo-derived side and rear
// bands.
#include "photos/lower.hpp"
#include "hair/projected.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace cv;
struct Texture {
    Mat xx, yy, xy, fine, broad;
    Texture(const Mat &bgr, double scale) {
        Mat y, dx, dy, low, mid, high;
        cvtColor(bgr, y, COLOR_BGR2GRAY);
        y.convertTo(y, CV_32F);
        GaussianBlur(y, high, {}, std::max(.45, .02 * scale));
        GaussianBlur(y, mid, {}, .065 * scale);
        GaussianBlur(y, low, {}, .18 * scale);
        fine = mid - high;
        broad = low - mid;
        Sobel(high, dx, CV_32F, 1, 0, 3, .125);
        Sobel(high, dy, CV_32F, 0, 1, 3, .125);
        GaussianBlur(dx.mul(dx), xx, {}, .1 * scale);
        GaussianBlur(dy.mul(dy), yy, {}, .1 * scale);
        GaussianBlur(dx.mul(dy), xy, {}, .1 * scale);
    }
    Vec2d axisAt(cv::Point p) const {
        double x = xx.at<float>(p), y = yy.at<float>(p);
        return Vec2d(y - x, -2 * xy.at<float>(p)) / std::max(x + y, 4.);
    }
};
// Compare on the same reference-supported pixels, including flat render patches.
void describe(FileStorage &report, const Texture &ref, const Texture &sample, const Mat &region,
              double scale) {
    double weight = 0, error = 0, coherence = 0, fine = 0, broad = 0, peaks = 0, connected = 0;
    std::vector<cv::Point> locations;
    findNonZero(region, locations);
    for (auto p : locations) {
        Vec2d a = ref.axisAt(p), b = sample.axisAt(p);
        double w = norm(a);
        if (w < .35)
            continue;
        double strength = norm(b);
        weight += w;
        coherence += w * strength;
        error += w * std::abs(.5 * std::atan2(a[0] * b[1] - a[1] * b[0], a.dot(b))) * 180 / CV_PI *
                     std::min(1., strength / .35) +
                 w * 45 * std::max(0., 1 - strength / .35);
        double ridge = sample.fine.at<float>(p);
        fine += w * std::abs(ridge);
        broad += w * std::abs(sample.broad.at<float>(p));
        if (ridge < 3.)
            continue;
        // A dark ridge must persist in both directions along the measured flow.
        double angle = .5 * std::atan2(a[1], a[0]);
        cv::Point d(cvRound(.105 * scale * std::cos(angle)), cvRound(.105 * scale * std::sin(angle)));
        cv::Rect bounds(0, 0, region.cols, region.rows);
        if (!bounds.contains(p + d) || !bounds.contains(p - d) || !region.at<uchar>(p + d) ||
            !region.at<uchar>(p - d))
            continue;
        peaks += w;
        if (sample.fine.at<float>(p + d) > 1 && sample.fine.at<float>(p - d) > 1)
            connected += w;
    }
    report << "{"
           << "weight" << weight;
    if (weight > 0) {
        report << "direction_deg" << error / weight << "coherence" << coherence / weight << "fine_contrast"
               << fine / weight << "group_contrast" << broad / weight << "ridge_weight" << peaks;
        if (peaks > 0)
            report << "continuity" << connected / peaks;
    }
    report << "}";
}
// Continuous stripes, interruptions and crossed fibres have identical base
// colours. They must remain distinguishable without a character fixture.
void testTexture() {
    constexpr double scale = 30;
    Mat stripes(96, 96, CV_8UC3, Scalar::all(180)), dots = stripes.clone(), flat = stripes.clone();
    Mat area = Mat::zeros(stripes.size(), CV_8U);
    area(cv::Rect(10, 10, 76, 76)).setTo(255);
    for (int x = 4; x < 96; x += 8) {
        stripes.col(x).setTo(Scalar::all(20));
        for (int y = 4; y < 96; y += 8)
            dots.at<Vec3b>(y, x) = Vec3b(20, 20, 20);
    }
    Texture original(stripes, scale);
    auto read = [&](const Mat &sample) {
        FileStorage out("test.json", FileStorage::WRITE | FileStorage::MEMORY);
        out << "sample";
        describe(out, original, Texture(sample, scale), area, scale);
        return FileStorage(out.releaseAndGetString(), FileStorage::READ | FileStorage::MEMORY);
    };
    auto same = read(stripes), cut = read(dots), turned = read(stripes.t()), empty = read(flat);
    require(double(same["sample"]["direction_deg"]) < 1e-6 && double(same["sample"]["continuity"]) > .99,
            "broken identity response");
    require(double(turned["sample"]["direction_deg"]) > 89, "crossed flow passed");
    require(!cut["sample"]["continuity"].empty() && double(cut["sample"]["continuity"]) < .1,
            "dots passed as strands");
    require(empty["sample"]["continuity"].empty() &&
                std::abs(double(empty["sample"]["direction_deg"]) - 45) < 1e-6,
            "flat region passed as measured");
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        namespace fs = std::filesystem;
        using namespace cv;
        using namespace hair;
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            testTexture();
            return 0;
        }
        require(argc == 5, "usage: taper_check HOME BEFORE AFTER OUT or HOME --backing SIDE_UNLIT OUT");
        auto home = fs::canonical(argv[1]), out = fs::weakly_canonical(fs::absolute(argv[4]));
        auto relative = out.lexically_relative(fs::canonical("out"));
        require(!relative.empty() && *relative.begin() != ".." && !fs::exists(out),
                "choose fresh output under out/");
        StageContext ctx{home.filename().string(), home, 0, "", [](auto &, const Timing &) {}};
        Ground g(ctx, true);
        require(g.views.size() == 2, "front and profile required");
        auto &v = g.views[1];
        auto field = photo::lower_scalp(ctx, g, v);
        Mat mask = photo::lower_mask(field);
        require(photo::lower_supported(countNonZero(mask), v.near),
                "insufficient evidence for a lower hairline");
        auto file = skin::input_path(home, skin::photos(home)[@"side"][@"photo"]);
        auto image = [&](const Path &path) {
            auto pixels = skin::image(path, v.w, v.h);
            Mat bgr;
            cvtColor(Mat(v.h, v.w, CV_8UC3, pixels.data()), bgr, COLOR_RGB2BGR);
            return bgr;
        };
        if (std::string_view(argv[2]) == "--backing") {
            const Mat atlas = image(argv[3]), photo = image(file);
            auto packed = projection::project_mesh(ctx, v, fitted_stand(home / "shape"), home / "hair");
            Mat gray;
            cvtColor(atlas, gray, COLOR_BGR2GRAY);
            Mat gaps = mask & (packed.cover <= .5f) & (gray > 0);
            require(countNonZero(gaps) > 0, "no observed gaps with valid albedo");
            Mat dim = gaps & (gray < 64);
            Mat marked = atlas.clone();
            marked.setTo(Scalar(52, 165, 245), dim);
            auto rect = boundingRect(mask);
            Mat page;
            hconcat(std::vector<Mat>{photo(rect), atlas(rect), marked(rect)}, page);
            require(fs::create_directories(out) && imwrite((out / "backing.png").string(), page),
                    "backing report failed");
            // Compare scalp-supported roots and packed strands separately.
            Mat roots = Mat::zeros(gray.size(), CV_8U), covered, target, confidence;
            for (size_t i = 0; i < g.p.size(); ++i) {
                auto p = g.held[1].first[i], q = v.at(p);
                auto pixel = cv::Point(cvRound(q[0]), cvRound(q[1]));
                if (rect.contains(pixel) && v.sees(p, g.held[1].second[i], .16) > .2)
                    roots.at<uchar>(pixel) = 255;
            }
            cv::GaussianBlur(packed.cover, covered, {}, .065 * v.near);
            v.cover.convertTo(target, CV_32F);
            target.setTo(0, v.hair == 0);
            GaussianBlur(target, target, {}, .065 * v.near);
            Mat dark = photo.clone(), bare = photo.clone();
            Mat missing = (target > .6f) & (covered < .12f) & (gray > 0);
            dark.setTo(Scalar(30, 170, 245), missing);
            bare.setTo(Scalar(165, 245, 30), roots);
            Mat alpha;
            covered.convertTo(confidence, CV_8U, 255);
            cvtColor(confidence, alpha, COLOR_GRAY2BGR);
            hconcat(std::vector<Mat>{photo(rect), bare(rect), alpha(rect), dark(rect)}, page);
            require(imwrite((out / "coverage.png").string(), page), "gap report failed");
            FileStorage stats((out / "backing.json").string(), FileStorage::WRITE);
            require(stats.isOpened(), "missing backing report");
            stats << "missing_fibre_pixels" << countNonZero(missing(rect));
            stats << "observed" << countNonZero(mask) << "gaps" << countNonZero(gaps) << "below_64"
                  << countNonZero(dim) << "mean_gap_luma" << mean(gray, gaps)[0] << "mean_gap_rgb"
                  << "[" << mean(atlas, gaps)[2] << mean(atlas, gaps)[1] << mean(atlas, gaps)[0] << "]";
            return 0;
        }
        Mat ref = image(file), before = image(Path(argv[2]) / "images/profile/studio.png"),
            after = image(Path(argv[3]) / "images/profile/studio.png");
        require(ref.size() == mask.size() && before.size() == ref.size() && after.size() == ref.size(),
                "expected matched photo grids");
        std::vector<cv::Point> contour;
        double lo = 1e9, hi = -lo, bottom = hi;
        for (auto &ear : g.ears)
            for (auto p : ear)
                if (p[0] * v.cam.at[0] > 0) {
                    auto q = v.at(p);
                    contour.emplace_back(cvRound(q[0]), cvRound(q[1]));
                    lo = std::min(lo, q[0]);
                    hi = std::max(hi, q[0]);
                    bottom = std::max(bottom, q[1]);
                }
        Mat zone = Mat::zeros(mask.size(), CV_8U);
        for (int i = 0; i < v.w * v.h; i++)
            if (mask.data[i]) {
                double rear = (i % v.w - (lo + hi) * .5) * (v.cam.axes[1] < 0 ? 1 : -1);
                zone.data[i] = rear < 0 ? 1 : (i / v.w < bottom ? 2 : 3);
            }
        auto box = (cv::boundingRect(mask) + cv::Size(96, 96) - cv::Point(48, 48)) & cv::Rect(0, 0, v.w, v.h);
        Mat page(box.height + 34, box.width * 3, CV_8UC3, Scalar(30, 28, 26));
        require(fs::create_directories(out), "existing output");
        FileStorage report((out / "profile.json").string(), FileStorage::WRITE);
        require(report.isOpened(), "cannot open taper report");
        report << "box" << box;
        Mat frames[] = {ref, before, after};
        // Include dense hair outside the taper mask. Close to the helix even a
        // few visible tubes can leave an obvious bright line in the render.
        require(contour.size() >= 3, "no visible ear");
        std::vector<cv::Point> hull;
        convexHull(contour, hull);
        Mat rim = Mat::zeros(mask.size(), CV_8U);
        fillConvexPoly(rim, hull, Scalar(255));
        dilate(rim, rim, hair::round_(.7, v.near));
        rim &= (v.hair != 0) & (v.cover > .6);
        report << "ear_rim"
               << "{"
               << "pixels" << countNonZero(rim);
        Mat original;
        for (int j = 0; j < 3; ++j) {
            Mat gray;
            cvtColor(frames[j], gray, COLOR_BGR2GRAY);
            gray.convertTo(gray, CV_32F);
            GaussianBlur(gray, gray, {}, .065 * v.near);
            if (!j) {
                original = gray;
                continue;
            }
            Mat delta = gray - original;
            report << (j == 1 ? "before" : "after") << "{"
                   << "bright_pixels" << countNonZero((delta > 24) & rim) << "dark_pixels"
                   << countNonZero((delta < -24) & rim) << "mae" << mean(abs(delta), rim)[0] << "}";
        }
        report << "}";
        Texture textures[] = {Texture(ref, v.near), Texture(before, v.near), Texture(after, v.near)};
        const char *keys[] = {"original", "before", "after"};
        const char *titles[] = {"Original", "Previous Studio", "New Studio"};
        const char *names[] = {"temple", "around_ear", "nape"};
        for (int i = 0; i < 3; i++) {
            frames[i](box).copyTo(page(cv::Rect(i * box.width, 34, box.width, box.height)));
            putText(page, titles[i], {i * box.width + 8, 22}, FONT_HERSHEY_SIMPLEX, .56, {240, 240, 240}, 1,
                    LINE_AA);
            Mat region = zone == i + 1;
            int count = countNonZero(region);
            report << names[i] << "{"
                   << "pixels" << count;
            if (count) {
                for (int j = 0; j < 3; j++) {
                    report << keys[j];
                    describe(report, textures[0], textures[j], region, v.near);
                }
                for (int j = 1; j < 3; j++) {
                    Mat diff;
                    absdiff(ref, frames[j], diff);
                    auto c = mean(diff, region);
                    double mae = (c[0] + c[1] + c[2]) / 3.;
                    report << (j == 1 ? "before_mae" : "after_mae") << mae;
                    std::cout << names[i] << " " << titles[j] << " RGB MAE " << mae << "\n";
                }
            }
            report << "}";
        }
        require(imwrite((out / "profile.png").string(), page) &&
                    imwrite((out / "bands.png").string(), zone * 80),
                "failed taper image");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
