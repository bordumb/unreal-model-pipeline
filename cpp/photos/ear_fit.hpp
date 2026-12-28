// Use the same cubic interpolation for local fitting and displacement recovery.
#pragma once

extern "C" int ll_fit(int, int, const float *, const float *, const float *, const double *, int, int, int,
                      double, double *, double *, double *);

namespace reader {
float cubic(float x);
} // namespace reader
