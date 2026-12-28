// Compute distance transforms, landmark masks and tiled image operations.
#pragma once
#include "images.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <functional>

namespace skin {
using Indices = std::vector<int>;
using Floats = std::vector<float>;
using Doubles = std::vector<double>;
using RGB = std::array<double, 3>;

void blocks(int count, std::function<void(int)> fn, int size = 4096);
void parallel(int count, std::function<void(int)> fn);
void each(int n, std::function<void(int)> fn, int size = 4096);
template <class T> T ramp(T x, double lo, double hi);

// Two chamfer sweeps. Carry the compact UV index of the closest occupied
// texel for seam extension. Distances and tie order match the 5x5 photo mask.
struct Distance {
    Indices value, closest;
    Distance(int w, int h, const Indices &seeds, bool label);
    float cm(int i, double px) const;
};

template <class T> std::vector<T> erode(const std::vector<T> &data, int w, int h, int radius);

using Point = std::array<int, 2>;
using XY = std::array<float, 2>;
std::vector<Point> hull(NSArray *array, int first, int end);

// Fill a convex polygon inclusively, including shallow rasterized edges.
void patch(Bytes &mask, int w, int h, const std::vector<Point> &poly);

Bytes feature_patch(NSDictionary *places, int w, int h, bool ears);
Floats feature_mask(NSDictionary *places, int w, int h, double px, bool ears);
Floats brow_only_mask(NSDictionary *places, int w, int h, double px);
} // namespace skin
