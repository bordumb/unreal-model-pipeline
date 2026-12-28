// Search scalp samples in compact leaves, retaining deterministic ties without heap allocation.
#include "hair/nearest.hpp"
namespace hair {
template <int K> Neighbours<K>::Neighbours() {
    ids.fill(INT_MAX);
    d.fill(std::numeric_limits<double>::infinity());
}
template <int K> void Neighbours<K>::offer(int i, double distance) {
    if (distance > d.back())
        return;
    int k = K - 1;
    while (k > 0 && (d[k - 1] > distance || (d[k - 1] == distance && ids[k - 1] > i))) {
        d[k] = d[k - 1];
        ids[k] = ids[k - 1];
        --k;
    }
    if (distance < d[k] || (distance == d[k] && i < ids[k])) {
        d[k] = distance;
        ids[k] = i;
    }
}
double Tree::Node::bound(V p) const {
    double sum = 0;
    for (int i = 0; i < 3; i++)
        sum += square(std::max({0., low[i] - p[i], p[i] - high[i]}));
    return sum;
}
void Tree::split(int k, int first, int last) {
    Node a{};
    a.low.fill(std::numeric_limits<double>::infinity());
    a.high.fill(-std::numeric_limits<double>::infinity());
    a.first = first;
    a.last = last;
    for (int i = first; i < last; i++)
        for (int j = 0; j < 3; j++) {
            a.low[j] = std::min(a.low[j], leaf[i].p[j]);
            a.high[j] = std::max(a.high[j], leaf[i].p[j]);
        }
    if (last - first > 12) {
        int j = 0;
        for (int i = 1; i < 3; i++)
            if (a.high[i] - a.low[i] > a.high[j] - a.low[j])
                j = i;
        int mid = (first + last) / 2;
        std::nth_element(leaf.begin() + first, leaf.begin() + mid, leaf.begin() + last,
                         [j](const Leaf &a, const Leaf &b) { return a.p[j] < b.p[j]; });
        a.child = int(nodes.size());
        nodes.resize(nodes.size() + 2);
        split(a.child, first, mid);
        split(a.child + 1, mid, last);
    }
    nodes[k] = a;
}
template <int K> void Tree::visit(int k, V p, Neighbours<K> &result) const {
    auto &node = nodes[k];
    if (node.child < 0) {
        for (int i = node.first; i < node.last; i++) {
            auto d = leaf[i].p - p;
            result.offer(leaf[i].i, dot(d, d));
        }
        return;
    }
    int a = node.child, b = a + 1;
    double x = nodes[a].bound(p), y = nodes[b].bound(p);
    if (x > y) {
        std::swap(x, y);
        std::swap(a, b);
    }
    if (x <= result.d.back())
        visit(a, p, result);
    if (y <= result.d.back())
        visit(b, p, result);
}
Tree::Tree() = default;
Tree::Tree(const Points &p) : nodes(1), leaf(p.size()) {
    require(!p.empty(), "no scalp neighbours");
    for (int i = 0; i < int(p.size()); i++)
        leaf[i] = {p[i], i};
    split(0, 0, int(p.size()));
}
template <int K> Neighbours<K> Tree::query(V p) const {
    require(leaf.size() >= K, "not enough scalp samples");
    Neighbours<K> result;
    visit(0, p, result);
    for (auto &v : result.d)
        v = std::sqrt(v);
    return result;
}
template struct Neighbours<1>;
template Neighbours<1> Tree::query<1>(V) const;
template struct Neighbours<4>;
template Neighbours<4> Tree::query<4>(V) const;
template struct Neighbours<6>;
template Neighbours<6> Tree::query<6>(V) const;
template struct Neighbours<8>;
template Neighbours<8> Tree::query<8>(V) const;
template struct Neighbours<9>;
template Neighbours<9> Tree::query<9>(V) const;
template struct Neighbours<11>;
template Neighbours<11> Tree::query<11>(V) const;
template struct Neighbours<12>;
template Neighbours<12> Tree::query<12>(V) const;
template struct Neighbours<16>;
template Neighbours<16> Tree::query<16>(V) const;
template struct Neighbours<24>;
template Neighbours<24> Tree::query<24>(V) const;
template struct Neighbours<40>;
template Neighbours<40> Tree::query<40>(V) const;
// Link only samples inside the actual radius. A fixed neighbour count can
// disconnect two valid strands of the same patch at their narrowest point.
void Tree::adjacent(int k, V p, double radius2, I &ids) const {
    const auto &node = nodes[k];
    if (node.bound(p) > radius2)
        return;
    if (node.child >= 0) {
        adjacent(node.child, p, radius2, ids);
        adjacent(node.child + 1, p, radius2, ids);
    } else
        for (int i = node.first; i < node.last; ++i) {
            V q = leaf[i].p - p;
            if (dot(q, q) <= radius2)
                ids.push_back(leaf[i].i);
        }
}
void Tree::within(V p, double radius, I &ids) const {
    ids.clear();
    if (!nodes.empty())
        adjacent(0, p, radius * radius, ids);
}
} // namespace hair
