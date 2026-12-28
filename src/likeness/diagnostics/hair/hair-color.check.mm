// Compare colour across neighbouring locks on the packaged Studio photo grid.
#include "../shared/review.hpp"
#include <algorithm>
#include <cmath>

namespace {
using namespace cv;
using namespace studio_review;

struct Field {
    Mat lab, across, coherence;
};

// A colour structure tensor also sees equal-lightness streaks. Its major axis
// points across the lock. Average along the tangent to suppress isolated glints.
Field field(const Mat &lab, const Mat &inside, double px) {
    Mat smooth, tensor = Mat::zeros(lab.size(), CV_32FC3);
    GaussianBlur(lab, smooth, {}, .05 * px);
    Mat dx, dy;
    Sobel(smooth, dx, -1, 1, 0);
    Sobel(smooth, dy, -1, 0, 1);
    std::vector<cv::Point> points;
    findNonZero(inside, points);
    for (cv::Point p : points) {
        auto x = dx.at<Vec3f>(p), y = dy.at<Vec3f>(p);
        tensor.at<Vec3f>(p) = {x.dot(x), y.dot(y), x.dot(y)};
    }
    GaussianBlur(tensor, tensor, {}, .13 * px);
    Field f{smooth, Mat::zeros(lab.size(), CV_32FC3), Mat::zeros(lab.size(), CV_32F)};
    auto sample = [&](Point2f p) {
        int x = int(p.x), y = int(p.y);
        float u = p.x - x, v = p.y - y;
        auto a = smooth.ptr<Vec3f>(y) + x, b = smooth.ptr<Vec3f>(y + 1) + x;
        return (a[0] * (1 - u) + a[1] * u) * (1 - v) + (b[0] * (1 - u) + b[1] * u) * v;
    };
    for (cv::Point p : points) {
        auto m = tensor.at<Vec3f>(p);
        float xx = m[0], yy = m[1], xy = m[2];
        float angle = .5f * std::atan2(2 * xy, xx - yy);
        Point2f n(std::cos(angle), std::sin(angle)), t(-n.y, n.x);
        f.coherence.at<float>(p) = std::hypot(xx - yy, 2 * xy) / (xx + yy + 1e-6f);
        auto group = [&](float offset) {
            Point2f q = Point2f(p) + n * (offset * px);
            Point2f step = t * (.09 * px);
            return (sample(q - 2 * step) + sample(q - step) + sample(q) + sample(q + step) +
                    sample(q + 2 * step)) *
                   .2f;
        };
        f.across.at<Vec3f>(p) = group(0) - .5f * (group(-.28f) + group(.28f));
    }
    return f;
}

struct Stats {
    Vec3f median, span, low, high;
};
Stats stats(const Mat &values, const Mat &mask) {
    std::vector<cv::Point> points;
    findNonZero(mask, points);
    check(!points.empty(), "empty sample");
    Stats s;
    std::vector<float> v(points.size());
    for (int k = 0; k < 3; ++k) {
        std::transform(points.begin(), points.end(), v.begin(),
                       [&](cv::Point p) { return values.at<Vec3f>(p)[k]; });
        std::sort(v.begin(), v.end());
        size_t tail = v.size() / 10;
        s.median[k] = v[v.size() / 2];
        s.low[k] = v[tail];
        s.high[k] = v[v.size() - 1 - tail];
        s.span[k] = s.high[k] - s.low[k];
    }
    return s;
}

Mat interior(const Mat &hair, double px) {
    // Leave room for the oblique samples, interpolation, blur and the image border.
    Mat mask = hair.clone(), dist;
    rectangle(mask, cv::Rect({}, hair.size()), Scalar(0), 1);
    distanceTransform(mask, dist, DIST_L2, DIST_MASK_PRECISE);
    return dist > (.50 * px + 2);
}

Mat lab_image(const Mat &bgr) {
    Mat rgb, lab;
    bgr.convertTo(rgb, CV_32F, 1. / 255);
    cvtColor(rgb, lab, COLOR_BGR2Lab);
    return lab;
}

Mat streaks(const Field &f, const Mat &mask) {
    Mat result(mask.size(), CV_8UC3, Scalar(31, 28, 26));
    const Vec3f base(75, 72, 70), light(105, 206, 255), dark(232, 154, 72);
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x) {
            if (!mask.at<uchar>(y, x))
                continue;
            float L = f.across.at<Vec3f>(y, x)[0];
            float w = std::min(1.f, std::abs(L) / 10);
            result.at<Vec3b>(y, x) = base * (1 - w) + (L > 0 ? light : dark) * w;
        }
    return result;
}

// Project onto the reference hue so an equally saturated wrong hue
// cannot hide a missing tint. Ignore near-neutral inputs and small changes.
bool lost_tint(Vec3f photo, Vec3f studio) {
    double chroma = std::hypot(photo[1], photo[2]);
    double retained = photo[1] * studio[1] + photo[2] * studio[2];
    return chroma >= 3. && retained < .5 * chroma * chroma && retained <= (chroma - 2.) * chroma;
}

bool lost_contrast(double photo, double studio) {
    return photo >= 5. && studio < .7 * photo && photo - studio >= 2.;
}

// Lock contrast can stay constant when the entire dark base turns grey.
// Use unblurred samples and one reference cutoff in both images. A fleck
// needs nearby darker neighbours, so a bright flat patch cannot replace it.
struct Flecks {
    Mat map;
    double fraction;
};
Flecks flecks(const Mat &lab, const Mat &mask, double px, double threshold) {
    Mat light, local;
    extractChannel(lab, light, 0);
    GaussianBlur(light, local, {}, .14 * px);
    Mat map = mask & (light >= threshold) & (light - local >= 6.);
    for (int y = 0; y < map.rows; ++y)
        for (int x = 0; x < map.cols; ++x)
            if (map.at<uchar>(y, x)) {
                auto p = lab.at<Vec3f>(y, x);
                if (std::hypot(p[1], p[2]) > 8.)
                    map.at<uchar>(y, x) = 0;
            }
    return {map, double(countNonZero(map)) / countNonZero(mask)};
}

struct Highlights {
    double p98, p995, p999;
    double score() const { return .30 * p98 + .50 * p995 + .20 * p999; }
};

Highlights highlights(const Mat &lab, const Mat &inside) {
    std::vector<float> levels;
    for (int y = 0; y < lab.rows; ++y)
        for (int x = 0; x < lab.cols; ++x)
            if (inside.at<uchar>(y, x))
                levels.push_back(lab.at<Vec3f>(y, x)[0]);
    check(!levels.empty(), "empty highlight sample");
    std::sort(levels.begin(), levels.end());
    auto p = [&](double q) { return levels[size_t((levels.size() - 1) * q)]; };
    return {p(.98), p(.995), p(.999)};
}

bool too_bright(Highlights photo, Highlights studio) {
    return studio.score() > photo.score() + 6. || studio.p995 > photo.p995 + 9.;
}

bool washed_out(double base_shift, double expected, double observed) {
    // Sparse glints also occur on unpigmented reflections in dark hair.
    return expected >= .02 && (base_shift >= 3. || (observed < .5 * expected && expected - observed >= .02));
}


// Sample the cheeks inside the original jaw contour. Mouth corners choose
// the visible side in profile. Use the same coordinates on both images and
// a neighbouring upper cheek as a local lighting control.
struct BeardBands {
    Mat patch, control;
};
BeardBands cheeks(cv::Size size, const std::array<Point2d, 106> &marks, bool profile) {
    BeardBands b{Mat::zeros(size, CV_8U), Mat::zeros(size, CV_8U)};
    double spans[] = {marks[52].x - marks[15].x, marks[31].x - marks[61].x};
    for (int i : {0, 1}) {
        if (spans[i] < .05 * size.width || (profile && spans[i] <= spans[1 - i]))
            continue;
        int sign = i ? -1 : 1;
        double mouth = marks[i ? 61 : 52].x;
        const int arc[] = {11, 12, 13, 14, 15, 16, 2, 3};
        for (int j = 0; j < 7; ++j) {
            auto p = marks[arc[j] + 16 * i], q = marks[arc[j + 1] + 16 * i];
            if (p.y < 0 || q.y >= size.height || q.y <= p.y)
                continue;
            for (int y = cvCeil(p.y); y < q.y; ++y) {
                double x = std::lerp(p.x, q.x, (y - p.y) / (q.y - p.y));
                if (sign * (mouth - x) < .45 * spans[i])
                    continue;
                bool upper = j < 2;
                auto at = [&](double u) { return cvRound(std::lerp(x, mouth, u)); };
                line(upper ? b.control : b.patch, {at(upper ? .60 : .09), y},
                     {at(upper ? .86 : .62), y}, Scalar(255));
            }
        }
    }
    return b;
}

struct BeardTone {
    double light, reference, shadow, silver;
};
BeardTone beard_tone(const Mat &lab, const BeardBands &b, double px) {
    double light = stats(lab, b.patch).median[0], ref = stats(lab, b.control).median[0];
    Mat value;
    extractChannel(lab, value, 0);
    return {light, ref, double(countNonZero(b.patch & (value < ref - 14.))) / countNonZero(b.patch),
            flecks(lab, b.patch, px, light + 6.).fraction};
}

bool darkened(const BeardTone &a, const BeardTone &b) {
    bool lost_silver = a.silver >= .02 && b.silver < .5 * a.silver;
    bool more_shadow = b.shadow > a.shadow + .12;
    return (lost_silver && more_shadow) ||
           (b.light < a.light - 3. && (b.light - b.reference < a.light - a.reference - 3. || more_shadow));
}

bool check_beard(FileStorage &report, const Mat &original, const Mat &rendered, FileNode points, double px,
                 const string &view) {
    std::array<Point2d, 106> marks;
    check(points.size() == marks.size(), "missing beard landmarks");
    for (int i = 0; i < 106; ++i)
        marks[i] = {points[i][0].real(), points[i][1].real()};
    auto b = cheeks(original.size(), marks, view == "profile");
    report << "beard" << "{" << "pixels" << countNonZero(b.patch);
    if (countNonZero(b.patch) < px * px || countNonZero(b.control) < .25 * px * px) {
        report << "status" << "insufficient_support" << "}";
        return false;
    }
    auto a = beard_tone(original, b, px), z = beard_tone(rendered, b, px);
    auto metrics = [&](string name, const BeardTone &t) {
        report << name << "{" << "median_l" << t.light << "cheek_l" << t.reference
               << "dark_fraction" << t.shadow << "neutral_flecks" << t.silver << "}";
    };
    metrics("original", a);
    metrics("studio", z);
    bool fail = darkened(a, z);
    report << "status" << (fail ? "darkened" : "review") << "}";
    std::cout << view << " beard L* " << a.light << " => " << z.light << ", dark fraction " << a.shadow
              << " => " << z.shadow << ", silver detail " << a.silver << " => " << z.silver << "\n";
    if (fail)
        std::cout << "FAIL " << view << " beard too dark relative to upper cheek\n";
    return fail;
}

Mat compare(FileStorage &report, const Review &review, string view, bool &failed) {
    auto [source, studio, row, camera] = review.read(view);
    auto path = fs::canonical(review.home / row["areas"].string());
    check(*path.lexically_relative(review.home).begin() != "..", "invalid areas path");
    Mat areas = imread(path.string(), IMREAD_UNCHANGED);
    check(areas.type() == CV_8UC1 && areas.size() == source.size(), "invalid area mask in " + view);
    auto at = camera["at"];
    double px = camera["zoom"].real() / std::hypot(at[0].real(), at[1].real());
    check(std::isfinite(px) && px > 0, "invalid camera scale");
    Mat hair = areas == 2, inside = interior(hair, px);
    int pixels = countNonZero(inside);
    report << view << "{"
           << "pixels_per_cm_estimate" << px << "interior_pixels" << pixels;
    Mat original = lab_image(source), rendered = lab_image(studio);
    if (px >= 10 && !review.manifest["inputs"]["hair/Beard.glb"].empty())
        failed |= check_beard(report, original, rendered, row["places"]["marks"]["at"], px, view);
    if (px < 10 || pixels < px * px) {
        report << "status"
               << "insufficient_hair_or_resolution"
               << "}";
        std::cout << view << " insufficient hair or resolution\n";
        return {};
    }
    Field a = field(original, inside, px), b = field(rendered, inside, px);
    // Fix support to the original. A flat render must not vote away missing streaks.
    Mat support = inside & (a.coherence > .40);
    bool enough = countNonZero(support) >= px * px;
    report << "oriented_pixels" << countNonZero(support);
    auto photo = stats(a.lab, inside), render = stats(b.lab, inside);
    report << "original_lab" << photo.median << "studio_lab" << render.median << "delta_lab"
           << (render.median - photo.median);
    bool missing_tint = lost_tint(photo.median, render.median);
    bool missing_detail = false;
    Mat palette;
    string result = "Too little directional detail";
    if (enough) {
        auto u = stats(a.across, support), v = stats(b.across, support);
        missing_detail = lost_contrast(u.span[0], v.span[0]);
        report << "original_streak_span_lab" << u.span << "studio_streak_span_lab" << v.span;
        Mat la, lb;
        extractChannel(a.across, la, 0);
        extractChannel(b.across, lb, 0);
        // Use the same reference locations for both swatches. Sorting Studio
        // independently would hide a light streak landing in the wrong place.
        if (u.low[0] < -.01 && u.high[0] > .01) {
            Mat colors(2, 2, CV_32FC3);
            for (int i : {0, 1}) {
                Mat region = support & (i ? la >= u.high[0] : la <= u.low[0]);
                auto p = stats(a.lab, region).median, q = stats(b.lab, region).median;
                colors.at<Vec3f>(0, i) = p;
                colors.at<Vec3f>(1, i) = q;
                report << (i ? "light_groups" : "dark_groups") << "{"
                       << "pixels" << countNonZero(region) << "original_lab" << p << "studio_lab" << q << "}";
            }
            cvtColor(colors, palette, COLOR_Lab2BGR);
            palette.convertTo(palette, CV_8U, 255);
        }
        // Signed agreement distinguishes displaced streaks from lost contrast.
        Scalar ma, mb, sa, sb;
        meanStdDev(la, ma, sa, support);
        meanStdDev(lb, mb, sb, support);
        if (sa[0] > .01 && sb[0] > .01)
            report << "placement_r" << mean((la - ma[0]).mul(lb - mb[0]), support)[0] / (sa[0] * sb[0]);
        result = format("Streak span L*   %.1f  to  %.1f", u.span[0], v.span[0]);
    }
    bool wash = false, bright_patch = false;
    if (photo.median[0] <= 35.) {
        double cut = photo.median[0] + 12.;
        auto ref = flecks(original, inside, px, cut), fit = flecks(rendered, inside, px, cut);
        Mat ra, rb, weight;
        auto density = [&](const Mat &input, Mat &output) {
            input.convertTo(output, CV_32F, 1. / 255);
            GaussianBlur(output, output, {}, .30 * px);
        };
        density(ref.map, ra);
        density(fit.map, rb);
        density(inside, weight);
        double local_error = mean(abs(ra - rb) / (weight + 1e-6), inside)[0];
        double shift = render.median[0] - photo.median[0];
        wash = washed_out(shift, ref.fraction, fit.fraction);
        auto before = highlights(original, inside), after = highlights(rendered, inside);
        bright_patch = too_bright(before, after);
        std::cout << view << " highlight L* " << before.score() << " => " << after.score()
                  << ", P99.5 " << before.p995 << " => " << after.p995 << "\n";
        report << "silver_detail" << "{" << "cut_l" << cut << "base_shift_l" << shift
               << "original_highlight_l" << before.score() << "studio_highlight_l" << after.score()
               << "original_p995_l" << before.p995 << "studio_p995_l" << after.p995
               << "overbright" << int(bright_patch)
               << "original_fraction" << ref.fraction << "studio_fraction" << fit.fraction
               << "local_density_mae" << local_error << "wash" << int(wash) << "}";
        std::cout << view << " neutral flecks " << ref.fraction << " => " << fit.fraction
                  << " local MAE " << local_error << " base shift " << shift << "\n";
    }
    bool mismatch = missing_tint || missing_detail || wash || bright_patch;
    failed |= mismatch;
    report << "lost_tint" << int(missing_tint);
    if (enough)
        report << "lost_contrast" << int(missing_detail);
    report << "status" << (mismatch ? "fail" : enough ? "review" : "insufficient_flow") << "}";
    if (mismatch)
        std::cout << "FAIL " << view << (missing_tint ? " reference tint lost" : "")
                  << (wash ? " dark base or neutral flecks lost" : "")
                  << (bright_patch ? " highlights too bright" : "") << (missing_detail ? " lock contrast lost" : "") << "\n";
    std::cout << view << " original " << photo.median << " Studio " << render.median << "  " << result
              << "\n";
    constexpr int width = 385, gap = 10;
    int pad = cvRound(px * .9);
    cv::Rect crop =
        (boundingRect(inside) + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) & cv::Rect({}, hair.size());
    int height = cvRound(crop.height * double(width) / crop.width);
    double scale = std::min(1., 410. / height);
    int w = std::max(1, cvRound(width * scale)), h = std::max(1, cvRound(height * scale));
    Mat sheet(h + (palette.empty() ? 95 : 133), 4 * width + 5 * gap, CV_8UC3, Scalar(31, 28, 26));
    auto text = [&](string s, int x, int y, double size = .53) {
        putText(sheet, s, {x, y}, FONT_HERSHEY_SIMPLEX, size, Scalar(244, 239, 231), 1, LINE_AA);
    };
    auto panel = [&](int col, string name, const Mat &img) {
        int x = gap + col * (width + gap);
        text(name, x, 27, .60);
        resize(img(crop), sheet(cv::Rect(x + (width - w) / 2, 42, w, h)), {w, h}, 0, 0, INTER_AREA);
    };
    panel(0, view + "   /   Original", source);
    panel(1, "Unreal Studio", studio);
    panel(2, "Original   /   streaks", streaks(a, support));
    panel(3, "Studio   /   streaks", streaks(b, support));
    text(format("Median L*   %.1f  to  %.1f", photo.median[0], render.median[0]), gap, h + 72);
    text(format("Yellow b*   %.1f  to  %.1f", photo.median[2], render.median[2]), width + 2 * gap, h + 72);
    text(result, width * 2 + 3 * gap, h + 72);
    text("Gold = lighter     Blue = darker", width * 3 + 4 * gap, h + 72);
    if (!palette.empty()) {
        for (int i : {0, 1})
            for (int j : {0, 1}) {
                int x = gap + i * (width + gap) + j * 190;
                sheet(cv::Rect(x, h + 89, 77, 27)).setTo(palette.at<Vec3b>(i, j));
                text(j ? "Light" : "Dark", x + 86, h + 109);
            }
        text("Swatches sample the same locations in both images.", 2 * width + 3 * gap, h + 109);
    }
    return sheet;
}

void self_test() {
    Mat locks(140, 160, CV_32FC3);
    for (int y = 0; y < locks.rows; y++)
        for (int x = 0; x < locks.cols; x++) {
            float s = std::sin(x * .52f);
            locks.at<Vec3f>(y, x) = {40 + 8 * s, 3, 10 + 6 * s};
        }
    double px = 24;
    Mat mask = interior(Mat(locks.size(), CV_8U, Scalar(255)), px);
    auto span = [&](const Mat &input) { return stats(field(input, mask, px).across, mask).span; };
    auto s = span(locks);
    check(s[0] > 15 && s[2] > 10, "missed streaks");
    check(norm(span(locks + Scalar(10, 0, 4)) - s) < .001, "global tint confused with contrast");
    Mat flat(locks.size(), CV_32FC3, Scalar(40, 3, 10));
    check(norm(span(.5 * locks + .5 * flat) - s * .5) < .001, "washed-out locks not detected");
    check(norm(span(flat)) < .001, "flat hair reported streaks");
    Mat pepper(locks.size(), CV_32FC3, Scalar(18, 0, 0));
    pepper.colRange(50, 53).setTo(Scalar(48, 0, 0));
    pepper.colRange(70, 73).setTo(Scalar(48, 12, 0));
    auto mixed = flecks(pepper, mask, px, 30.);
    auto subdued = highlights(pepper, mask);
    Mat hot = pepper.clone();
    hot.at<Vec3f>(50, 51)[0] = 100.;
    check(!too_bright(subdued, highlights(hot, mask)), "single glint read as a white lock");
    hot.colRange(50, 53).setTo(Scalar(89, 0, 0));
    check(too_bright(subdued, highlights(hot, mask)), "white lock hidden by matching median");
    check(mixed.map.at<uchar>(60, 51) && !mixed.map.at<uchar>(60, 71), "neutral fleck detection");
    check(washed_out(0., mixed.fraction, flecks(flat, mask, px, 30.).fraction) &&
              washed_out(4., mixed.fraction, mixed.fraction) && !washed_out(0., mixed.fraction, mixed.fraction)
              && !washed_out(4., 0., 0.) && !washed_out(0., .015, .004), "washed out or unsupported mixture");
    BeardTone reference{29, 39, .32, .01};
    check(darkened(reference, {21, 40, .58, .002}) && !darkened(reference, {22, 32, .32, .01}) &&
              !darkened(reference, reference), "beard colour confused with lighting");
    check(darkened({23, 34, .30, .05}, {21, 35, .49, .012}), "missed loss of peppered beard");
    Mat tint = locks.clone();
    tint.forEach<Vec3f>([](Vec3f &p, const int *) { p[0] = 40; });
    check(span(tint)[2] > 10 && span(tint)[0] < .001, "equal-lightness streaks lost");
    check(lost_tint({9, 2, 3}, {10, .5, 1}) && lost_tint({9, -2, -3}, {9, 2, 3}),
          "missed a strong loss of reference hue");
    check(!lost_tint({8, 1, 1}, {7, 0, 0}) && !lost_tint({10, 2, 4}, {20, 2, 4}),
          "neutral or exposure-only change flagged");
    check(lost_contrast(8., 4.) && !lost_contrast(3., .8) && !lost_contrast(8., 7.), "contrast gate");
    check(!countNonZero(interior(Mat::zeros(locks.size(), CV_8U), px)), "empty mask");
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        cv::setNumThreads(1);
        if (argc == 2 && string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        check(argc == 5, "expected character, output, review and prior review");
        Review review(argv[1], argv[3]);
        auto out = fs::weakly_canonical(fs::absolute(argv[2]));
        auto rel = out.lexically_relative(fs::canonical("out"));
        check(!rel.empty() && *rel.begin() != ".." && !fs::exists(out), "choose fresh output under out/");
        FileStorage report("hair-color.json", FileStorage::WRITE | FileStorage::MEMORY);
        report << "review" << review.review.filename().string();
        bool failed = false;
        std::vector<Mat> rows;
        for (string view : {"front", "profile"}) {
            auto row = compare(report, review, view, failed);
            if (!row.empty())
                rows.push_back(row);
        }
        check(fs::create_directories(out), "output already exists");
        if (!rows.empty()) {
            Mat sheet;
            vconcat(rows, sheet);
            check(imwrite((out / "hair-color.png").string(), sheet), "cannot write sheet");
        }
        std::ofstream json(out / "hair-color.json");
        json << report.releaseAndGetString();
        json.close();
        check(json.good(), "cannot write metrics");
        return failed ? 1 : 0;
    }
} catch (const std::exception &e) {
    std::cerr << "hair-color: " << e.what() << '\n';
    return 1;
}
