// Landmark-padded eye and brow distances for the experimental photographed hairline.
#pragma once
#include "core/masks.hpp"
#include <opencv2/imgproc.hpp>
namespace photo {
inline cv::Mat margins(int w, int h, NSDictionary *places, bool brows, const cv::Mat &area = {}) {
    skin::Bytes labels(w * h);
    if (places.count)
        for (int start : brows ? std::array<int, 2>{43, 97} : std::array<int, 2>{33, 87})
            skin::patch(labels, w, h, skin::hull(places[@"marks"][@"at"], start, start + (brows ? 9 : 10)));
    cv::Mat mask(h, w, CV_8U, labels.data());
    if (!brows)
        mask |= (area == 3);
    if (!cv::countNonZero(mask))
        return {};
    cv::Mat result;
    cv::distanceTransform(mask == 0, result, cv::DIST_L2, 5);
    return result;
}
inline double eye_taper(float distance, double near) {
    return std::clamp((distance / near - 1.) / (1.3 - 1.), 0., 1.);
}
inline cv::Mat brow_mask(int w, int h, NSDictionary *places, double near) {
    auto distances = margins(w, h, places, true);
    require(!distances.empty(), "missing brow contour");
    skin::each(w * h, [&](int i) {
        auto &x = distances.ptr<float>()[i];
        double t = std::clamp((1. - x / near) / .4, 0., 1.);
        x = float(t * t * (3. - 2. * t));
    });
    return distances;
}
} // namespace photo
