#pragma once
#include "light/layout.hpp"
#include <opencv2/core.hpp>
namespace skin {
struct Shoulder {
    cv::Mat delta;
    double stripe = 0, sourceCurve = 0, renderCurve = 0;
    int pixels = 0;
};
Shoulder shoulder_error(const cv::Mat &source, const cv::Mat &studio, const cv::Mat &unlit,
                        const cv::Mat &valid, double px);
cv::Mat shoulder_domain(const cv::Mat &valid, const cv::Mat &material, double px);
int correct_shoulder(const StageContext &, const Mesh &, const Layout &, const Layout &, const Stand &,
                     const Camera &, const Doubles &, NSDictionary *, Bytes &, Bytes &, const cv::Mat &,
                     const Path &report = {}, cv::Mat *footprint = nullptr);
} // namespace skin
