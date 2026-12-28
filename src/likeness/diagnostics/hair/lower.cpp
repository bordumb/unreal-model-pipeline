// A matched, pre-clearance estimate, never a replacement for checking the
// actual render.
#include "photos/lower.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
namespace hair {
void sweep_report(const cv::Mat &want, const cv::Mat &before, const cv::Mat &after, const Path &dir) {
    auto box = cv::boundingRect(want > .05);
    if (box.empty())
        return;
    std::filesystem::create_directories(dir);
    cv::Mat sheet;
    cv::hconcat(std::vector<cv::Mat>{want(box), before(box), after(box)}, sheet);
    sheet.convertTo(sheet, CV_8U, 200);
    cv::copyMakeBorder(sheet, sheet, 26, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar::all(25));
    int k = 0;
    for (auto title : {"Target", "Deficit", "Unfilled"})
        cv::putText(sheet, title, {box.width * (k++) + 3, 19}, cv::FONT_HERSHEY_SIMPLEX, .46,
                    cv::Scalar::all(240));
    require(cv::imwrite((dir / "ear-budget.png").string(), sheet), "cannot save ear budget");
}
void lower_report(const Photo &v, const cv::Mat &signal, const cv::Mat &before, const cv::Mat &after,
                  int count, int guided, const Path &dir) {
    std::filesystem::create_directories(dir);
    cv::Mat mask = photo::lower_mask(signal);
    auto box = cv::boundingRect(mask);
    if (box.empty())
        return;
    box = (box + cv::Size(36, 36) - cv::Point(18, 18)) & cv::Rect(0, 0, v.w, v.h);
    cv::Mat page(box.height + 34, 3 * box.width, CV_8UC3, cv::Scalar(30, 28, 26));
    cv::Mat fields[] = {signal, before, after};
    const char *titles[] = {"Skin signal", "Strands before", "Strands after"};
    for (int j = 0; j < 3; j++) {
        cv::Mat bytes, colour;
        fields[j](box).convertTo(bytes, CV_8U, 255);
        cv::applyColorMap(bytes, colour, cv::COLORMAP_VIRIDIS);
        colour.setTo(cv::Scalar(40, 39, 38), v.hair(box) == 0);
        colour.copyTo(page(cv::Rect(j * box.width, 34, box.width, box.height)));
        cv::putText(page, titles[j], {j * box.width + 6, 23}, cv::FONT_HERSHEY_SIMPLEX,
                    std::min(.56, box.width / 310.), {245, 245, 245}, 1, cv::LINE_AA);
    }
    require(cv::imwrite((dir / "lower.png").string(), page), "lower report failed");
    cv::FileStorage out((dir / "lower.json").string(), cv::FileStorage::WRITE);
    require(out.isOpened(), "lower data failed");
    out << "affected" << count << "guided" << guided << "pixels" << cv::countNonZero(mask) << "box" << box
        << "mean_signal" << cv::mean(signal, mask)[0] << "before" << cv::mean(before, mask)[0] << "after"
        << cv::mean(after, mask)[0];
}
} // namespace hair
