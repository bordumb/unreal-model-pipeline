// Grow static facial fibres from fitted views and publish only after all posed checks.
#pragma once
#include "hair/ground.hpp"
#include <span>

namespace hair {
struct FibreTraits;
namespace beard {
// Observations are in fitted centimetres. Supply the front view first, then the optional profile.
struct View {
    const Camera &camera;
    const D &positions;
    const cv::Mat &colour, &depth;
};
// Contiguous silhouette past the fitted skin, in centimetres per image row.
D profile_reach(const View &, I *skin_edge = nullptr);
// Projected endpoint in pixels, forward displacement in centimetres.
double tip_adjustment(const View &, const I &edge, const D &reach, V end, double lateral, double length_support);
Bundle grow(const Mesh &, const D &rest, std::span<const View>, const cv::Mat &room, const FibreTraits &,
            double scale);
} // namespace beard
int write_beard(const Ground &, const Stand &, const Path &, const FibreTraits &);
} // namespace hair
