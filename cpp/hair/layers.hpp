// Internal lock boundaries are independent of skin visibility and fibre
// density.
#pragma once
#include "comb.hpp"

namespace hair {
namespace layer_math {
cv::Point2d tangent(const cv::Mat &, cv::Point);
bool inside(const cv::Mat &, cv::Point);
} // namespace layer_math
struct Seam {
    std::vector<cv::Point> path;
    double contrast;
};
struct Layers {
    std::vector<Seam> major, minor;
    cv::Mat shift; // camera right, down and depth offsets in cm
    cv::Mat id;    // pair of bordering major seams, zero outside supported locks
};
Layers measure_layers(const cv::Mat &linear, const cv::Mat &grain, const cv::Mat &dense, double px);
std::vector<Layers> plan_layers(Comb &);
void shape_layers(const Comb &, Bundle &, const std::vector<Layers> &);
void fill_temples(const Comb &, Bundles &, bool silver = false);
void support_volume(const Comb &, Bundles &);
void fill_fringe(const Comb &, Bundles &, const FibreTraits &);
cv::Mat silver_support(const cv::Mat &rgb, const cv::Mat &hair, const cv::Mat &clear,
                       const cv::Mat &gaps, double px, cv::Mat *contrast = nullptr);
struct Crown {
    cv::Mat distance, weight, relief;
};
Crown crown_map(const Photo &, const Layers &, const cv::Mat &openings, double bottom);
double crown_limit(const Ground &, const Photo &);
double crown_compression(double inward, double offset);
void dress_crown(Comb &, Bundles &, const std::vector<Layers> &, bool fill_roof);
bool fit_crown_roof(const Comb &, Bundles &);
void balance_roof(const Comb &, Bundles &);
double backing_demand(double target, double cover, double depth);
double temple_deficit(double cover, double hidden, double opening);
double temple_weight(double deficit, double inward);
cv::Mat temple_support(const cv::Mat &hair, const cv::Mat &clear, const cv::Mat &cover, const cv::Mat &gaps,
                       double px);

void layer_report(const Photo &, const Layers &, const cv::Mat &gaps, const Path &folder);
} // namespace hair
