// Thin singular decomposition and trust-region fitting for the photo reader.
#pragma once
#include "heads.hpp"
#include <functional>
namespace solve {
struct ThinSvd {
    D u, s, vt;
    ThinSvd(D &column_major, int rows, int cols);
};
double grouped(const double *values, size_t count);
void refine_cameras(D &parameters, const D &scales, const std::function<D(const D &)> &residual);
} // namespace solve
