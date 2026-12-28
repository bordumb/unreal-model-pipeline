// Measure the median intensity in place, with a caller-specific empty sample diagnostic.
#pragma once
#include <vector>

namespace photometry {
double median(std::vector<double> &v, const char *empty = "no reliable lamp observations");
} // namespace photometry
