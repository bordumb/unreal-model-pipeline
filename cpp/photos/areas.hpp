// Build photo masks from tracked landmarks and face contours.
#pragma once
#include "marks.hpp"

namespace reader {
Mat border(const Mat &mask, int connectivity);
F3 median_color(const Mat &image, const Mat &mask);
// The background can vary slowly in both dimensions. Grow the connected
// boundary support before allowing terms above the constant coefficient.
Mat wall(const Mat &im);
// March subpixel wall crossings. Keys identify shared horizontal and
// vertical edges exactly, even when a sample lies on an integer coordinate.
Curve outline(const Mat &probability);
Mat between(cv::Size size, const Curve &up, const Curve &low, double less);
void face_patch(Mat &mask, const Curve &marks, initializer_list<Pair> ranges);
void areas(const StageContext &ctx, Photo &v);
} // namespace reader
