// Estimate initial cameras and head coefficients from photo marks.
#pragma once
#include "photos/marks.hpp"
namespace reader {
// Calibrate the detector's apparent yaw using the same mirrored head samples.
Pair calibrated(const MarkFile &marks, double angle);
struct Guess {
    Photo &im;
    double yaw, sure, scale;
    std::array<V, 106> base;
    D move;
    D spread;
    Camera camera(const Params &v) const;
    Guess(Photo &im, const MarkFile &marks, const D &mean, const D &ways);
};
void holdout(const StageContext &ctx, vector<Photo> &views);
D rough(const StageContext &ctx, vector<Photo> &views, const Basis &basis);
} // namespace reader
