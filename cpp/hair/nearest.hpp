// Exact finite 3D neighbours in deterministic distance and index order.
#pragma once
#include "hair/distribution.hpp"
namespace hair {
template <int K> struct Neighbours {
    std::array<int, K> ids;
    std::array<double, K> d;
    Neighbours();
    void offer(int index, double squared);
};
class Tree {
    struct Leaf {
        V p;
        int i;
    };
    struct Node {
        V low, high;
        int first, last, child = -1;
        double bound(V) const;
    };
    std::vector<Node> nodes;
    std::vector<Leaf> leaf;
    void adjacent(int, V, double, I &) const;
    void split(int, int, int);
    template <int K> void visit(int, V, Neighbours<K> &) const;

  public:
    void within(V p, double radius, I &ids) const;
    Tree();
    explicit Tree(const Points &);
    template <int K> Neighbours<K> query(V p) const;
};
} // namespace hair
