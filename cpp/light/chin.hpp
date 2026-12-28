#pragma once
#include "light/layout.hpp"
#include <opencv2/core.hpp>
#include <span>

namespace skin {
struct ChinBand {
    cv::Mat lift;
    double offset_cm = 0;
    double strength = 0;
    double support = 0;
    cv::Mat target, weight;
};

// Compare crest-to-trough contrast in the unlit projection and reference.
ChinBand chin_band(const cv::Mat &atlas_luma, const cv::Mat &photo_luma, const cv::Mat &valid,
                   std::span<const cv::Point2d> jaw, double px);
ChinBand profile_band(const cv::Mat &atlas, const cv::Mat &photo, const cv::Mat &valid, cv::Point2d tip,
                      int facing, double px);
int repair_chin(const StageContext &ctx, const Mesh &mesh, const Layout &layout, const Camera &camera,
                const Doubles &points, NSDictionary *view, Bytes &rgb, const Path &report = {},
                NSDictionary *patch = nil, bool profile = false);
} // namespace skin
