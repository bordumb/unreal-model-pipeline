// Estimate soft hair coverage immediately outside a measured upper ear.
// Calibrate separately for each view so a global change of exposure isn't a gap.
#pragma once
#include <opencv2/imgproc.hpp>
namespace photo {
struct Sweep {
    cv::Mat alpha, band;
    cv::Rect crop;
    double contrast = 0;
};
inline Sweep ear_sweep(const cv::Mat &rgb, const std::vector<cv::Point> &ear, int forward) {
    Sweep result;
    if (ear.size() < 3)
        return result;
    auto box = cv::boundingRect(ear);
    int h = box.height;
    if (h < 20 || box.width < .2 * h || box.width > h)
        return result;
    int mid = box.x + box.width / 2;
    auto bounds = cv::Rect(0, 0, rgb.cols, rgb.rows);
    auto sample = [&](double dx, double dy, double radius) {
        int r = std::max(2, cvRound(h * radius));
        return cv::Rect(mid + cvRound(forward * dx * h) - r, box.y + cvRound(h * dy) - r, 2 * r, 2 * r) &
               bounds;
    };
    auto top = sample(0, -.19, .105), cheek = sample(.68, .53, .105);
    if (top.area() < .02 * h * h || cheek.area() < .02 * h * h)
        return result;
    auto mean = [&](cv::Rect r) {
        auto c = cv::mean(rgb(r));
        return cv::Vec3d(c[0], c[1], c[2]);
    };
    auto bare = mean(cheek), axis = mean(top) - bare;
    result.contrast = cv::norm(axis);
    if (result.contrast < 38)
        return result;
    std::vector<cv::Point> hull;
    cv::convexHull(ear, hull);
    cv::Mat mask = cv::Mat::zeros(rgb.size(), CV_8U);
    cv::fillConvexPoly(mask, hull, 255);
    result.crop =
        cv::Rect(mid - cvRound(.83 * h), box.y - cvRound(.32 * h), cvRound(1.66 * h), cvRound(1.13 * h)) &
        bounds;
    result.alpha = cv::Mat::zeros(rgb.size(), CV_64F);
    result.band = cv::Mat::zeros(rgb.size(), CV_8U);
    cv::Mat sm;
    cv::GaussianBlur(rgb, sm, {}, std::max(.6, .008 * h));
    for (int y = result.crop.y; y < result.crop.br().y; ++y)
        for (int x = result.crop.x; x < result.crop.br().x; ++x) {
            double dx = forward * (x - mid) / double(h), dy = (y - box.y) / double(h);
            if (dx < -.59 || dx > .62 || dy < -.16 || dy > (dx < 0 ? .56 : .36) || mask.at<uchar>(y, x))
                continue;
            cv::Vec3d observed = sm.at<cv::Vec3b>(y, x);
            double t = (observed - bare).dot(axis) / axis.dot(axis);
            result.alpha.at<double>(y, x) = std::clamp((t - .12) / .8, 0., 1.);
            result.band.at<uchar>(y, x) = dx < 0 ? 1 : 2;
        }
    return result;
}
} // namespace photo
