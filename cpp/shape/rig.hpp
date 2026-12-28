// Load body and head joints and evaluate posed meshes.
#pragma once
#include "rim.hpp"
#include "core/stand.hpp"

// Offline pose fitting consumes an exported body rig. All joints live in
// centimetres in body space until projection through a fixed fitted camera.
namespace pose {
using namespace solve;
using Mat = std::array<V, 3>;
using Angles = std::array<double, 14>;
using Block = std::array<double, 32>;
using skin::Bytes;
using skin::Stand;
constexpr Angles usual{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 12, 0, 0};
constexpr Angles deviation{8, 8, 14, 5, 5, 8, 5, 5, 5, 5, 6, 6, 8, 8};
const std::array<std::string, 8> names{"head",       "neck_02",    "neck_01",    "spine_05",
                                       "clavicle_l", "upperarm_l", "clavicle_r", "upperarm_r"};
const std::array<const char *, 14> tags{"torso_x",  "torso_y",   "torso_z",    "neck_x",     "neck_y",
                                        "neck_z",   "left_y",    "left_z",     "right_y",    "right_z",
                                        "left_arm", "right_arm", "left_swing", "right_swing"};
constexpr Mat identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
V apply3(const Mat &m, V v);
Mat multiply(const Mat &a, const Mat &b);
Mat rotate(V v);
Mat align(V from, V to);
V back(const Stand &s, V v);
Stand read_stand(const fs::path &home);

template <class T> std::vector<T> binary(const fs::path &path);

struct Joint {
    Mat r;
    V shift;
};
using Transforms = std::array<Joint, 8>;
struct Part {
    D points;
    std::vector<Block> weights;
    Mesh topology;
    int n;
    Part(const fs::path &shape, const fs::path &models, NSArray *bones, bool head);
};

struct Rig {
    const Stand stand;
    Part head, body;
    Mesh whole;
    std::array<V, 8> joints;
    V elbows[2];
    std::vector<Block> basis;
    I active, tri;
    Rig(const fs::path &shape, const fs::path &models, NSDictionary *bones);
    void join();
    Transforms turns(const Angles &x) const;
    D posed(const Angles &x) const;
};
} // namespace pose
