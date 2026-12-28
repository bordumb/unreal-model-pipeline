// Local profile defects can disappear in whole-head statistics or diffuse Studio lighting.
#include "review.hpp"
namespace {
using namespace studio_review;
using namespace cv;

// Include enclosed islands even when the photo parser excluded them from hair.
Mat islands(const Mat &area, double scale) {
    Mat outside = area != 2;
    copyMakeBorder(outside, outside, 1, 1, 1, 1, BORDER_CONSTANT, Scalar(255));
    floodFill(outside, cv::Point(), Scalar(0), nullptr, {}, {}, 8);
    Mat holes = outside(cv::Rect(1, 1, area.cols, area.rows)) & (area == 1);
    Mat ids, stats, centres, kept = Mat::zeros(area.size(), CV_8U);
    int n = connectedComponentsWithStats(holes, ids, stats, centres);
    for (int i = 1; i < n; i++) {
        double cm2 = stats.at<int>(i, CC_STAT_AREA) / (scale * scale);
        if (cm2 >= .08 && cm2 < 16.)
            kept.setTo(255, ids == i);
    }
    return kept;
}
Mat luminance(const Mat &image, double sigma) {
    Mat g;
    cvtColor(image, g, COLOR_BGR2GRAY);
    g.convertTo(g, CV_32F);
    GaussianBlur(g, g, {}, sigma);
    return g;
}
// The delivery pullover is green. Detect a strip of warm skin below its
// first visible rim and above more cloth. Ignore the open neck itself.
Mat collar(const Mat &image, double scale) {
    Mat holes = Mat::zeros(image.size(), CV_8U);
    int reach = std::max(3, cvRound(2.5 * scale));
    for (int x = 0; x < image.cols; ++x) {
        int above = -reach, run = 0;
        for (int y = image.rows / 2; y < image.rows; ++y) {
            auto bgr = image.at<Vec3b>(y, x);
            bool cloth = bgr[1] > bgr[2] + 8 && bgr[1] > bgr[0] + 1;
            if (cloth) {
                if (run == 0 && y - above <= reach) {
                    for (int j = above + 1; j < y; ++j) {
                        auto p = image.at<Vec3b>(j, x);
                        if (p[2] > p[1] + 10 && p[2] > p[0] + 12)
                            holes.at<uchar>(j, x) = 255;
                    }
                }
                if (++run >= 3)
                    above = y;
            } else
                run = 0;
        }
    }
    return holes;
}
int largest(const Mat &mask) {
    Mat ids, stats, centers;
    int n = connectedComponentsWithStats(mask, ids, stats, centers);
    int peak = 0;
    for (int i = 1; i < n; ++i)
        // An upright sliver alongside the neck can simply be the back rim.
        // Only score the broad pockets created by a recrossing at the clavicle.
        if (stats.at<int>(i, CC_STAT_WIDTH) > stats.at<int>(i, CC_STAT_HEIGHT))
            peak = std::max(peak, stats.at<int>(i, CC_STAT_AREA));
    return peak;
}

// A hard sun can cast a broad shadow. Look for local minima bracketed by
// brighter skin on both sides, discounting features already present in Studio.
struct Valley {
    double score = 0;
    cv::Point at;
};
Valley trough(const Mat &studio, const Mat &sun, const Mat &face, cv::Rect roi, double scale, bool neck) {
    Valley worst;
    roi &= cv::Rect({}, face.size());
    Mat inside;
    erode(face, inside, getStructuringElement(MORPH_ELLIPSE, cv::Size(5, 5)));
    for (int y = roi.y; y < roi.br().y; y++)
        for (int x = roi.x; x < roi.br().x; x++) {
            cv::Point c(x, y);
            if (!inside.at<uchar>(c))
                continue;
            for (double r : {.32, .55, .82})
                for (int k = -2; k <= 2; k++) {
                    double theta = (neck ? 0. : 1.57) + k * .23;
                    cv::Point d(cvRound(r * scale * cos(theta)), cvRound(r * scale * sin(theta)));
                    cv::Point a = c - d, b = c + d;
                    if (!a.inside(cv::Rect({}, face.size())) || !b.inside(cv::Rect({}, face.size())) ||
                        !inside.at<uchar>(a) || !inside.at<uchar>(b))
                        continue;
                    auto depth = [&](const Mat &m) {
                        return std::min(m.at<float>(a), m.at<float>(b)) - m.at<float>(c);
                    };
                    double score = depth(sun) - std::max(0.f, depth(studio));
                    if (score > worst.score)
                        worst = {score, c};
                }
        }
    return worst;
}
// Compare with both the actual source streak and its diffuse render. A
// natural part that is light in all three images is not an outdoor defect.
bool excess(double original, double studio, double sun) {
    double control = std::max({0., original, studio});
    return sun > control + 20. && sun > 1.65 * control;
}
void test() {
    check(excess(25, 26, 58) && !excess(43, 54, 60) && !excess(1, 3, 18), "bad streak control");
    Mat cloth(120, 120, CV_8UC3, Scalar(63, 89, 41));
    cloth.rowRange(0, 75).setTo(Scalar(70, 90, 155));
    check(largest(collar(cloth, 20)) == 0, "flagged open neck");
    rectangle(cloth, {76, 84, 5, 17}, Scalar(70, 90, 155), FILLED);
    check(largest(collar(cloth, 20)) == 0, "flagged projecting collar lip");
    rectangle(cloth, {45, 84, 20, 6}, Scalar(70, 90, 155), FILLED);
    check(largest(collar(cloth, 20)) == 120, "missed exposed skin through collar");
    Mat a(120, 120, CV_8U, Scalar(2));
    rectangle(a, {33, 47, 47, 5}, Scalar(1), FILLED);
    check(countNonZero(islands(a, 20)) == 235, "missed internal strip");
    line(a, {0, 47}, {33, 47}, Scalar(1));
    check(countNonZero(islands(a, 20)) == 0, "flagged open part");
    Mat face(120, 120, CV_8U, Scalar(255)), studio(120, 120, CV_32F, Scalar(120)), sun = studio.clone();
    cv::Rect roi(30, 30, 60, 60);
    sun.colRange(60, 120).setTo(80.);
    check(trough(studio, sun, face, roi, 20, true).score == 0, "flagged shadow edge");
    sun.colRange(66, 120).setTo(120.);
    check(trough(studio, sun, face, roi, 20, true).score > 35, "missed notch");
    check(trough(sun, sun, face, roi, 20, true).score == 0, "flagged common feature");
}
bool run(Review &r, const fs::path &out) {
    FileStorage log((out / "metrics.json").string(), FileStorage::WRITE);
    check(log.isOpened(), "cannot write report");
    bool failed = false;
    for (string key : {"front", "profile"}) {
        auto [original, studio, row, cam] = r.read(key);
        auto file = "images/" + key + "/unreal.png";
        verify(r.review / file, r.manifest["files"][file]);
        Mat sun = imread((r.review / file).string(), IMREAD_UNCHANGED);
        check(sun.size() == studio.size() && sun.type() == CV_8UC3, "unmatched outdoor frame");
        auto path = fs::canonical(r.home / row["areas"].string());
        check(*path.lexically_relative(r.home).begin() != "..", "invalid label path");
        Mat area = imread(path.string(), IMREAD_UNCHANGED);
        check(area.type() == CV_8U && area.size() == studio.size(), "unmatched labels");
        double scale = cam["zoom"].real() / std::hypot(cam["at"][0].real(), cam["at"][1].real());
        check(scale >= 1 && scale < 1000, "invalid camera scale");
        Mat holes = islands(area, scale);
        Mat originalGray = luminance(original, .05 * scale), studioGray = luminance(studio, .05 * scale),
            sunGray = luminance(sun, .05 * scale);
        Mat maps[] = {original.clone(), studio.clone(), sun.clone()};
        Mat cut = collar(sun, scale);
        int opening = largest(cut);
        bool broken = opening >= std::max(12., .03 * scale * scale);
        if (broken) {
            std::cout << key << " FAIL skin visible through fitted collar, largest patch " << opening
                      << " pixels\n";
            failed = true;
            Mat outline;
            dilate(cut, outline, getStructuringElement(MORPH_ELLIPSE, {7, 7}));
            maps[2].setTo(Scalar(55, 45, 245), outline & ~cut);
        }
        log << key << "{"
            << "collar_largest_px" << opening << "collar_break" << int(broken) << "island_px"
            << countNonZero(holes) << "islands"
            << "[";
        Mat ids, stats, ctr;
        int n = connectedComponentsWithStats(holes, ids, stats, ctr);
        for (int i = 1; i < n; i++) {
            auto rect =
                cv::Rect(stats.at<int>(i, 0), stats.at<int>(i, 1), stats.at<int>(i, 2), stats.at<int>(i, 3));
            Mat m = ids == i, rim;
            int k = cvRound(scale * .45) * 2 + 1;
            dilate(m, rim, getStructuringElement(MORPH_ELLIPSE, {k, k}));
            rim &= area == 2;
            if (!countNonZero(rim))
                continue;
            auto contrast = [&](const Mat &g) { return mean(g, m)[0] - mean(g, rim)[0]; };
            double a = contrast(originalGray), b = contrast(studioGray), c = contrast(sunGray);
            bool defect = excess(a, b, c);
            if (defect)
                std::cout << key
                          << " FAIL excess outdoor contrast within a skin-labelled island inside hair\n";
            failed |= defect;
            log << "{"
                << "bounds" << rect << "source" << a << "studio" << b << "outdoors" << c << "excess"
                << int(defect) << "}";
            for (auto &im : maps)
                rectangle(im, rect, defect ? Scalar(45, 40, 255) : Scalar(50, 210, 240), 2);
            std::cout << key << " enclosed skin " << rect << " local differences " << a << " " << b << " "
                      << c << "\n";
        }
        log << "]";
        if (key == "profile") {
            auto marks = row["places"]["marks"]["at"];
            check(marks.size() == 106, "missing profile landmarks");
            auto mark = [&](int i) { return Point2d(marks[i][0].real(), marks[i][1].real()); };
            auto chin = mark(0);
            int k = std::abs(mark(1).x - chin.x) > std::abs(mark(17).x - chin.x) ? 1 : 17;
            auto ear = mark(k);
            double length = std::abs(ear.x - chin.x);
            Mat face = area == 1;
            for (bool neck : {false, true}) {
                Point2d p = neck ? Point2d(ear.x, chin.y + scale * 1.55)
                                 : Point2d(.42 * ear.x + .58 * chin.x, chin.y - 2.3 * scale);
                double dx = length * (neck ? .22 : .23), dy = (neck ? 1.35 : 1.) * scale;
                cv::Rect roi(cvRound(p.x - dx), cvRound(p.y - dy), cvRound(dx * 2), cvRound(dy * 2));
                auto v = trough(studioGray, sunGray, face, roi, scale, neck);
                string name = neck ? "neck" : "jaw";
                log << name << "{"
                    << "bounds" << roi << "dip" << v.score << "peak" << v.at << "}";
                std::cout << name << " outdoor dip " << v.score << " at " << v.at << "\n";
                for (auto &im : maps) {
                    rectangle(im, roi, Scalar(208, 175, 65), 1);
                    if (v.score >= 5.)
                        circle(im, v.at, cvRound(.38 * scale), Scalar(20, 160, 255), 2);
                }
            }
        }
        log << "}";
        Mat layout;
        hconcat(maps, 3, layout);
        copyMakeBorder(layout, layout, 40, 0, 0, 0, BORDER_CONSTANT, Scalar::all(28));
        const char *names[] = {"Original", "Unreal Studio", "Unreal Outdoors"};
        for (int j = 0; j < 3; ++j)
            putText(layout, names[j], {j * studio.cols + 14, 27}, FONT_HERSHEY_SIMPLEX, .65, Scalar::all(245),
                    1, LINE_AA);
        check(imwrite((out / (key + ".png")).string(), layout), "cannot write comparison");
    }
    return failed;
}
} // namespace
int main(int argc, char **argv) try {
    @autoreleasepool {
        cv::setNumThreads(1);
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            test();
            return 0;
        }
        studio_review::check(argc == 5, "expected character, output, review and previous");
        auto out = fs::weakly_canonical(fs::absolute(argv[2]));
        auto rel = out.lexically_relative(fs::canonical("out"));
        studio_review::check(!rel.empty() && *rel.begin() != ".." && fs::create_directories(out),
                             "choose a fresh output under out/");
        Review review(argv[1], argv[3]);
        if (run(review, out)) {

            return 1;
        }
        return 0;
    }
} catch (const std::exception &e) {
    std::cerr << "outdoors: " << e.what() << "\n";
    return 1;
}
