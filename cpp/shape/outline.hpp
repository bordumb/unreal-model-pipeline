// Warp a projected boundary to the observed silhouette.
#pragma once
#include "pose_fit.hpp"
#include <queue>
namespace pose {
// Split only the compact 2-D contours. Near-first search retains the first
// equidistant point reached, which matters for integer-pixel stair steps.
class OutlineTree {
    struct Node {
        int lo, hi, left = -1, right = -1, axis = 0;
        double split = 0;
    };
    const Line &points;
    std::vector<Node> nodes;
    I ids;
    int build(int lo, int hi);

  public:
    explicit OutlineTree(const Line &data);
    struct Best {
        int id = -1;
        double d = INFINITY;
    };
    Best nearest(Pair q) const;
};
struct Boundary {
    Line at, way;
    explicit Boundary(const cv::Mat &mask);
};

// Minimum-degree linear RBF with a constant polynomial. Vertices sharing
// the same local centres share one factorization and both displacement solves.
class Warp {
    using Key = std::array<int, 60>;
    const Line &at, &go;
    struct Work {
        Key ids;
        I vertices;
    };

  public:
    Warp(const Line &positions, const Line &shifts);
    Line sample(const Line &query) const;
};

void follow(const StageContext &ctx, D &p, const Mesh &mesh, const Camera &cam, const cv::Mat &area);
} // namespace pose
