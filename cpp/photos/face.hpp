// Detect faces and estimate landmarks, identity and head rotation.
#pragma once
#include "sampler.hpp"
#include <simd/simd.h>
#include <future>
#include <numbers>
#include <optional>

namespace photo {
// Frozen 68-point calibration array. Read just the verified little-endian
// float data from the local NumPy payload. Never execute a pickle.
struct Pose {
    std::array<simd_double4, 68> basis{};
    Pose();
    Point angles(const float *pred, Warp crop) const;
};

struct Detection {
    float score, x, y, right, bottom;
    std::array<Point, 5> kps;
    float area(float extra = 0) const;
    bool overlaps(const Detection &b) const;
    Warp align() const;
};
struct Face {
    Point angles;
    double height;
    std::array<Point, 106> marks{};
    std::array<float, 512> embedding{};
};

struct Finder {
    using Sheet = Sampler::Sheet;
    const StageContext &ctx;
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "likeness"};
    Sampler sample;
    std::optional<Pose> pose;
    Network detector, landmarks;
    std::optional<Network> pose_net, identity;
    Finder(const StageContext &ctx, const Path &dir, bool load_identity = true, bool load_pose = true);
    std::optional<Detection> detect(const Sheet &sheet, const Panel &p);
    std::optional<Face> face(const Sheet &sheet, Panel view, bool need_id, bool need_marks);
};
} // namespace photo
