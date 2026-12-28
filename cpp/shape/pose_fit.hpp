// Fit upper-body joint angles to the silhouette.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include "rig.hpp"

extern "C" int ll_pose(int, int, int, int, int, int, int, const double *, const double *, const int *,
                       const int *, double, double, double, double *);

namespace pose {
struct Result {
    Angles x = usual;
    double before = 0, after = 0;
};
struct Trials {
    const Rig &rig;
    const StageContext &ctx;
    Camera cam;
    D basis;
    I queries;
    Mat projection;
    V offset;
    Trials(const Rig &r, const StageContext &context, NSDictionary *camera, const cv::Mat &area);
    F evaluate(std::span<const Angles> poses) const;
    Result fit() const;
};
} // namespace pose
