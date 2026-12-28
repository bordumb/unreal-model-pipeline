// Compare local scalp and beard detail on the original photo grid of a finished studio review.
#include "../shared/review.hpp"

namespace {
using namespace cv;
using namespace studio_review;
struct Crop {
    string label;
    cv::Rect box;
};

std::vector<Crop> windows(FileNode marks, bool profile, cv::Size size) {
    check(marks.size() == 106, "expected 106 landmarks");
    auto point = [&](int i) { return Point2d(marks[i][0].real(), marks[i][1].real()); };
    auto eyes = (point(38) + point(88)) * .5;
    auto chin = point(0);
    double h = chin.y - eyes.y;
    check(h > 0 && h < size.height, "invalid eye to chin height");
    std::vector<Crop> crops;
    auto add = [&](string name, Point2d center, double dx, double dy, double extent) {
        int side = cvRound(h * extent);
        cv::Rect r(cvRound(center.x + dx * h - side * .5), cvRound(center.y + dy * h - side * .5), side,
                   side);
        check(side >= 8 && (r & cv::Rect({}, size)) == r, "clipped crop " + name);
        crops.push_back({name, r});
    };
    if (profile) {
        // Anchor at the visible jaw hinge and mirror offsets when looking image-left.
        int sign = point(86).x > eyes.x ? 1 : -1;
        Point2d hinge = point(sign > 0 ? 1 : 17);
        add("Scalp", hinge, -.22 * sign, -.64, .49);
        add("Temple", hinge, .15 * sign, -.31, .35);
        add("Sideburn", hinge, .17 * sign, .04, .22);
        add("Cheek", hinge, .32 * sign, .46, .31);
        add("Upper lip", point(71), -.04 * sign, -.035, .14);
        add("Chin", chin, -.17 * sign, -.11, .24);
    } else {
        add("Scalp", eyes, 0, -.76, .21);
        for (int side : {-1, 1}) {
            Point2d edge = point(side < 0 ? 1 : 17);
            string suffix = side < 0 ? " L" : " R";
            add("Temple" + suffix, edge, 0, -.27, .14);
            add("Sideburn" + suffix, edge, -.015 * side, .18, .12);
            add("Cheek" + suffix, point(side < 0 ? 16 : 32), -.085 * side, .01, .16);
        }
        add("Upper lip", point(71), 0, -.055, .13);
        add("Chin", chin, 0, -.08, .19);
    }
    return crops;
}

Mat luma(const Mat &image) {
    Mat rgb, y;
    image.convertTo(rgb, CV_32F);
    cvtColor(rgb, y, COLOR_BGR2GRAY);
    return y;
}

// Filter the full frame before cropping so the window boundary creates no artificial edges.
Mat detail(const Mat &y, double sigma) {
    Mat blurred;
    GaussianBlur(y, blurred, {}, sigma);
    return y - blurred;
}

Mat compare_view(FileStorage &report, const Review &review, string view) {
    auto [source, studio, row, camera] = review.read(view);
    auto crops = windows(row["places"]["marks"]["at"], view == "profile", source.size());
    Mat a = luma(source), b = luma(studio);
    constexpr int tile = 170, pitch = tile * 2 + 24, height = tile + 54;
    Mat sheet(height * ((crops.size() + 2) / 3), 3 * pitch, CV_8UC3, Scalar(27, 25, 24));
    std::vector<Mat> photo_detail, studio_detail;
    for (double sigma : {1., 4.}) {
        photo_detail.push_back(detail(a, sigma));
        studio_detail.push_back(detail(b, sigma));
    }
    report << view << "[";
    for (int i = 0; i < int(crops.size()); ++i) {
        auto [label, r] = crops[i];
        report << "{"
               << "region" << label << "xywh" << r << "luma_mae" << norm(a(r), b(r), NORM_L1) / r.area()
               << "rgb_mae" << norm(source(r), studio(r), NORM_L1) / (3. * r.area()) << "detail"
               << "[";
        for (int j : {0, 1}) {
            Mat p = photo_detail[j](r), s = studio_detail[j](r);
            report << "{"
                   << "sigma_px" << (j ? 4 : 1) << "photo_mean_abs" << norm(p, NORM_L1) / r.area()
                   << "studio_mean_abs" << norm(s, NORM_L1) / r.area() << "residual_mae"
                   << norm(p, s, NORM_L1) / r.area() << "}";
        }
        report << "]"
               << "}";
        int x = i % 3 * pitch + 10, y = i / 3 * height;
        auto caption = [&](string text, int dx, int dy, double scale, Scalar color) {
            putText(sheet, text, {x + dx, y + dy}, FONT_HERSHEY_SIMPLEX, scale, color, 1, LINE_AA);
        };
        caption(view + "  /  " + label, 0, 19, .52, Scalar(246, 246, 246));
        for (int j : {0, 1}) {
            int dx = j * (tile + 4);
            caption(j ? "Studio" : "Photo", dx, 39, .44, Scalar(198, 215, 156));
            resize((j ? studio : source)(r), sheet(cv::Rect(x + dx, y + 45, tile, tile)), {tile, tile}, 0, 0,
                   INTER_LINEAR);
        }
    }
    report << "]";
    return sheet;
}
} // namespace

int main(int argc, char **argv) try {
    @autoreleasepool {
        check(argc == 4, "usage: fibres character-home review-dir fresh-output-dir");
        cv::setNumThreads(1);
        auto home = fs::canonical(argv[1]), review = fs::canonical(argv[2]),
             out = fs::weakly_canonical(fs::absolute(argv[3]));
        auto root = fs::canonical("out");
        check(!fs::exists(out) && *out.lexically_relative(root).begin() != "..",
              "choose a fresh folder under out/");
        Review inputs(home, review);
        cv::FileStorage report("fibres.json", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
        report << "units"
               << "0-255, original pixel grid"
               << "detail_metric"
               << "luma minus Gaussian-smoothed luma";
        auto front = compare_view(report, inputs, "front");
        auto profile = compare_view(report, inputs, "profile");
        check(fs::create_directories(out), "output already exists");
        check(cv::imwrite((out / "front.png").string(), front) &&
                  cv::imwrite((out / "profile.png").string(), profile),
              "cannot save crops");
        std::ofstream json(out / "fibres.json");
        json << report.releaseAndGetString();
        json.close();
        check(json.good(), "cannot save fibres.json");
        return 0;
    }
} catch (const std::exception &e) {
    std::cerr << "fibres: " << e.what() << '\n';
    return 1;
}
