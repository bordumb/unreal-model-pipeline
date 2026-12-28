// Slide projected outlines to nearby image edges.
#pragma once
#include "ear_registration.hpp"
#include <bit>

namespace reader {
double dist2(P p);
P unit(P p);
I nearest(const Curve &points, P p, int count);
// The comparison implementation uses OpenCV 5 floating-coordinate
// interpolation. OpenCV 4 remap snaps to 1/32 pixel, so sample directly.
cv::Vec2f sample2(const Mat &field, P p);
P coord(const Mat &field, P p);
double radial(P v);
// Uniform permutation from PCG64 seed zero. Preserve the reference's
// rejection draws, then keep at most 400 displacement constraints.
void subsample(I &v);
struct Edges {
    Curve rim, near;
    vector<I> beside;
    explicit Edges(const Mat &on, const D &far);
    P across(const Mat &move, int i) const;
    D edge_strength(const Mat &move, Fields &fields, double sigma, double reach, I &found,
                    Curve &dirs) const;
    void slide(Mat &move, Fields &fields, double reach, double sigma) const;
};
} // namespace reader
