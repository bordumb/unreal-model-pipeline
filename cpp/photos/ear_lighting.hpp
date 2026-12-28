// Estimate ear illumination and shadow reach.
#pragma once
#include "marks.hpp"

extern "C" int ll_visibility(int, int, int, int, int, int, const double *, const double *, const double *,
                             const double *, double *);
namespace reader {
// A light basis for every visible point, including cast shadows. Camera
// and photometric reductions stay in double. The reference CPU path also
// retains double precision for shadow probes at occlusion boundaries.
using Nine = cv::Vec<double, 9>;
struct Reach {
    D depth;
    vector<int64_t> faces;
    Mat bare, features;
    Reach(const StageContext &ctx, const Mesh &m, const D &p, const Camera &cam, int samples);
};
Camera resized(Camera c, cv::Size size, double scale);
std::array<Nine, 2> lamps(const StageContext &ctx, const Mesh &m, const D &p, const Camera &c,
                          const Mat &green);
} // namespace reader
