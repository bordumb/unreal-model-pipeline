// Compare the solved head with the measured front photo before any pose or wear step.
#pragma once
#include "shape/rim.hpp"

namespace solve {
void write_width(const StageContext &ctx, const Camera &cam, const Mesh &skin, const D &mean, const D &head,
                 const Line &marks, const skin::Bytes &rgb, const skin::Bytes &areas, const fs::path &dir);
void report_width(const StageContext &ctx, const Basis &basis, const D &head, const std::vector<View> &views,
                  const D &x);
} // namespace solve
