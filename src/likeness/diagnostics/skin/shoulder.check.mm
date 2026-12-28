// Compare the paired Studio deltoid with the photo and the projected chest material.
#include "../shared/review.hpp"
#include "light/shoulder.hpp"
// Compare the forward-facing edge separately from the broad skin statistics.
// A soft or displaced light boundary is evidence for review, not for painting.
static void contour(const studio_review::Pair &pair, const cv::Mat &valid, double px, int forward,
                    const std::filesystem::path &folder) {
    auto box = cv::boundingRect(valid);
    if (box.empty())
        return;
    int r = std::max(1, cvRound(.22 * px));
    auto tone = [&](cv::Mat image) {
        cv::Mat mono;
        cv::cvtColor(image, mono, cv::COLOR_BGR2GRAY);
        mono.convertTo(mono, CV_32F);
        cv::GaussianBlur(mono, mono, {}, .13 * px);
        return mono;
    };
    auto a = tone(pair.source), b = tone(pair.studio);
    cv::Mat inside;
    cv::distanceTransform(valid, inside, cv::DIST_L2, 5);
    cv::Mat marks = pair.studio.clone();
    std::vector<double> ref, observed;
    for (int y = box.y; y < box.br().y; ++y) {
        auto fall = [&](const cv::Mat &image, int x) {
            return image.at<float>(y, x - forward * r) - image.at<float>(y, x + forward * r);
        };
        int edge = -1;
        double high = 4;
        for (int x = std::max(r, box.x); x < std::min(box.br().x, valid.cols - r); ++x) {
            if ((x - box.x - .5 * box.width) * forward < 0 || inside.at<float>(y, x) < 2 * r)
                continue;
            if (fall(a, x) > high) {
                edge = x;
                high = fall(a, x);
            }
        }
        if (edge < 0)
            continue;
        double got = fall(b, edge);
        ref.push_back(high);
        observed.push_back(got);
        cv::circle(marks, {edge, y}, 1, got < .65 * high ? cv::Scalar(15, 40, 230) : cv::Scalar(100, 210, 65),
                   -1);
    }
    cv::FileStorage log((folder / "curve.json").string(), cv::FileStorage::WRITE);
    studio_review::check(log.isOpened(), "cannot write contour metrics");
    log << "rows" << int(ref.size()) << "span_pixels" << 2 * r;
    if (ref.size() >= px)
        log << "original_median_drop" << skin::percentile(ref) << "studio_median_drop"
            << skin::percentile(observed);
    cv::Mat sheet;
    cv::hconcat(std::vector<cv::Mat>{pair.source(box), pair.studio(box), marks(box)}, sheet);
    cv::copyMakeBorder(sheet, sheet, 30, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(24));
    int i = 0;
    for (auto label : {"Original", "Studio", "Red: weaker or displaced"})
        cv::putText(sheet, label, {(i++) * box.width + 5, 21}, cv::FONT_HERSHEY_SIMPLEX, .52,
                    cv::Scalar::all(240));
    studio_review::check(cv::imwrite((folder / "curve.png").string(), sheet), "cannot save contour");
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            using namespace studio_review;
            check(argc == 5, "expected character, output, review and previous");
            Review review(argv[1], argv[3]);
            auto pair = review.read("profile");
            for (auto file : {"shape/posed_side_body.bin", "shape/posed_side_head.bin", "shape/stands.json",
                              "shape/cameras.json", "light/skin.png", "light/body.png"})
                verify(review.home / file, review.manifest["inputs"][file]);
            StageContext ctx{review.home.filename().string(),
                             review.home,
                             0,
                             "",
                             [](const std::string &, const Timing &) {},
                             {},
                             {},
                             {},
                             {}};
            auto mesh = match::heads("models/heads", true);
            skin::Layout layout(ctx, mesh, skin::Head, skin::Size, nullptr);
            skin::Layout torso(ctx, mesh, skin::Body, skin::Size, nullptr);
            skin::Stand stand(skin::json(ctx.home / "shape/stands.json"));
            auto cam = match::camera(skin::json(ctx.home / "shape/cameras.json")[@"side"]);
            auto rgb = skin::image(ctx.home / "light/skin.png", skin::Size, skin::Size);
            auto body = skin::image(ctx.home / "light/body.png", skin::Size, skin::Size);
            cv::Mat studio, valid;
            cv::cvtColor(pair.studio, studio, cv::COLOR_BGR2RGB);
            check(fs::create_directories(argv[2]), "need fresh report directory");
            skin::correct_shoulder(ctx, mesh, layout, torso, stand, cam, stand.person(ctx.home, "side", mesh),
                                   skin::photos(ctx.home)[@"side"], rgb, body, studio, argv[2], &valid);
            double px = cam.zoom / std::hypot(cam.at[0], cam.at[1] - 6, cam.at[2] - 172);
            contour(pair, valid, px, cam.at[0] < 0 ? 1 : -1, argv[2]);
            return 0;
        } catch (const std::exception &e) {
            std::cerr << e.what() << std::endl;
            return 2;
        }
    }
}
