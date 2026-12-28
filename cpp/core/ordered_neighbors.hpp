// Query nearest points with encounter-order tie handling for duplicates and lattices.
#pragma once
#include "vector.hpp"
#include <span>
#include <vector>
namespace geometry {
// The caller retains the coordinates for the lifetime of the tree.
class OrderedNeighbors {
    using V = Vec<3>;
    struct Node {
        int a, b, axis = -1, left = 0, right = 0;
        double x = 0;
    };
    std::span<const V> xyz;
    int leaf;
    V low, high;
    std::vector<int> order;
    std::vector<Node> nodes;
    int split(int a, int b);

  public:
    OrderedNeighbors(std::span<const V> points, int leaf_size);
    void query(V point, std::span<int> result) const;
};
} // namespace geometry
