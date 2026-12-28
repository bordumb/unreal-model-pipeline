// Fractional visible scalp on the photographed lower hairline.
#pragma once
#include "hair/ground.hpp"
namespace photo {
inline cv::Mat lower_mask(const cv::Mat &signal) { return signal > .095; }
inline bool lower_supported(int pixels, double pixels_per_cm) {
    return pixels >= .22 * pixels_per_cm * pixels_per_cm;
}
cv::Mat lower_scalp(const StageContext &, const hair::Ground &, const hair::Photo &);
cv::Mat lower_filter(const StageContext &, const cv::Mat &evidence, int radius);
// Minimum share of the fitted skin visible underneath accepted strands.
struct Backing {
    cv::Mat skin, guard;
};
Backing lower_backing(const StageContext &, const cv::Mat &signal, const cv::Mat &coverage);
} // namespace photo
