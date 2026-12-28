// Fit the projected ear to local image gradients.
#pragma once
#include "ear_fit.hpp"
#include "ear_lighting.hpp"
#include "areas.hpp"

namespace reader {
Mat blur_plane(const Mat &t, double sigma);
Mat slopes(const Mat &t);
Mat edges(const Mat &t, double width);
struct Fields {
    Mat bright, red, bare, tint;
    std::map<double, Mat> cache;
    explicit Fields(const Mat &im);
    Mat at(double sigma);
};
struct Fit {
    double cost, shade;
    Mat move;
};
// Exhaustive search on the chosen backend, followed by Adam refinement
// over six affine parameters and a regularised 8x8 displacement field.
Fit pull(const StageContext &ctx, Fields &fields, const Reach &reach, const Mat &on, const Curve &rim,
         const Curve &near, P corner, Nine lamp);
} // namespace reader
