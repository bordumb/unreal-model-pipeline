// Trace eyelids and folds and locate visible irises.
#pragma once
#include "areas.hpp"
extern "C" int ll_circles(int device, const char *path, int w, int h, const float *grey, const float *masks,
                          const double *at, double low, double high, double reach, double wide, double *out,
                          Timing *time);
extern "C" int ll_fold(int n, int m, const double *cost, int *path);
namespace reader {
// Natural cubic smoothing spline. Solve the curvature system on the observed
// samples, interpolating only across short gaps in the selected fold.
D smooth_fold(const I &k, const D &value);
void fold(Photo &v, const Mat &grey, string side);
void irises(const StageContext &ctx, Photo &v);
void features(const StageContext &ctx, Photo &v);
} // namespace reader
