// Compact support lets a neighbour enter or leave the control set at zero weight.
#pragma once
#include <algorithm>
#include <array>
namespace hair {
inline void taper(std::array<double, 8> &w) {
    const double radius = std::max(w.back(), 1e-3);
    for (auto &v : w) {
        double x = v / radius;
        double y = std::max(1. - x * x, 0.);
        v = y * y;
    }
    double sum = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
    for (auto &v : w)
        v /= std::max(sum, 1e-9);
}
} // namespace hair
