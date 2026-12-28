// Calibrate the target head and body against a preset.
#pragma once
#include "rig.hpp"

// Both meshes use centimetres. A Stand applies a right-handed similarity
// transform to row vectors. Only feedback and mesh exchange round to float.
namespace wear {
using namespace solve;
using pose::binary;
using pose::Mat;
using pose::Stand;
using skin::Bytes;
constexpr int skin_count = 24049;
constexpr int columns = 3 * skin_count;

V point(const F &p, int i);
NSArray *row(V p);
double determinant(const Mat &r);

struct Target {
    F wanted;
    Bytes face;
    NSDictionary *page;
    double worst_mm;
};

NSDictionary *calibrate(const F &stock, const F &here, const Bytes &face);

Target fit(const StageContext &ctx, const Mesh &mesh, const F &stock, const F &here, const D &solved);

NSDictionary *feedback(const Target &goal, const F &now, F &asked, int turn);

NSData *npy(const Stand &st, const F &now);
} // namespace wear
