// Preserve heap encounter order on tied cutoffs in the root and outline fits.
#include "ordered_neighbors.hpp"
#include "core.h"
#include <algorithm>
#include <cmath>
#include <climits>
#include <numeric>
namespace geometry {
namespace {
// Strict comparisons and left-first descent are important for equal keys.
template <class Item> struct Heap {
    std::vector<Item> items;
    void push(Item it) {
        int i = items.size();
        items.push_back(it);
        while (i > 0 && it.priority < items[(i - 1) / 2].priority) {
            items[i] = items[(i - 1) / 2];
            i = (i - 1) / 2;
        }
        items[i] = it;
    }
    Item pop() {
        Item top = items.front(), it = items.back();
        items.pop_back();
        if (!items.empty()) {
            int n = items.size(), i = 0;
            while (2 * i + 1 < n) {
                int k = 2 * i + 1;
                if (k + 1 < n && items[k + 1].priority < items[k].priority)
                    k++;
                if (it.priority <= items[k].priority)
                    break;
                items[i] = items[k];
                i = k;
            }
            items[i] = it;
        }
        return top;
    }
};

} // namespace
OrderedNeighbors::OrderedNeighbors(std::span<const V> points, int leaf_size)
    : xyz(points), leaf(leaf_size), order(xyz.size()) {
    require(!points.empty() && points.size() <= INT_MAX / 2 && leaf > 0, "invalid ordered neighbour input");
    std::iota(order.begin(), order.end(), 0);
    low = high = xyz[0];
    for (auto p : xyz)
        for (int i = 0; i < 3; i++) {
            low[i] = std::min(low[i], p[i]);
            high[i] = std::max(high[i], p[i]);
        }
    split(0, order.size());
}
int OrderedNeighbors::split(int a, int b) {
    int id = nodes.size();
    nodes.push_back({a, b});
    if (b - a <= leaf)
        return id;
    V lo = xyz[order[a]], hi = lo;
    for (int i = a; i < b; i++)
        for (int k = 0; k < 3; k++) {
            lo[k] = std::min(lo[k], xyz[order[i]][k]);
            hi[k] = std::max(hi[k], xyz[order[i]][k]);
        }
    int axis = 0;
    for (int k = 1; k < 3; k++)
        if (hi[k] - lo[k] > hi[axis] - lo[axis])
            axis = k;
    if (hi[axis] == lo[axis])
        return id;
    int mid = a + (b - a) / 2;
    auto start = order.begin();
    std::nth_element(start + a, start + mid, start + b,
                     [&](int i, int j) { return xyz[i][axis] < xyz[j][axis]; });
    double x = xyz[order[mid]][axis];
    auto cut = [&](int end) {
        return std::partition(start + a, start + end, [&](int i) { return xyz[i][axis] < x; }) - start;
    };
    int p = cut(mid);
    if (p == a) {
        x = std::nextafter(lo[axis], INFINITY);
        p = cut(b);
    }
    int left = split(a, p), right = split(p, b);
    nodes[id] = {a, b, axis, left, right, x};
    return id;
}
void OrderedNeighbors::query(V v, std::span<int> result) const {
    require(!result.empty() && result.size() <= xyz.size(), "invalid ordered neighbour count");
    int count = result.size();

    struct Box {
        double priority = 0;
        int id = 0;
        V edge{};
    };
    struct Spot {
        double priority;
        int id;
    };
    Heap<Box> pending;
    Heap<Spot> hits;
    pending.items.reserve(32);
    hits.items.reserve(count);
    Box here;
    for (int i = 0; i < 3; i++) {
        double d = std::max({0., low[i] - v[i], v[i] - high[i]});
        here.edge[i] = d * d;
        here.priority += d * d;
    }
    double limit = INFINITY;
    for (;;) {
        auto &node = nodes[here.id];
        if (node.axis < 0) {
            for (int j = node.a; j < node.b; j++) {
                int i = order[j];
                double d = 0;
                for (int k = 0; k < 3; k++) {
                    double x = xyz[i][k] - v[k];
                    d += x * x;
                }
                if (d >= limit)
                    continue;
                if (hits.items.size() == count)
                    hits.pop();
                hits.push({-d, i});
                if (hits.items.size() == count)
                    limit = -hits.items[0].priority;
            }
            if (pending.items.empty())
                break;
            here = pending.pop();
        } else {
            if (here.priority > limit)
                break;
            Box far = here;
            int a = node.axis;
            double x = v[a] - node.x;
            here.id = x < 0 ? node.left : node.right;
            far.id = x < 0 ? node.right : node.left;
            far.priority += x * x - far.edge[a];
            far.edge[a] = x * x;
            if (far.priority < here.priority)
                std::swap(here, far);
            if (far.priority <= limit)
                pending.push(far);
        }
    }

    require(hits.items.size() == result.size(), "insufficient finite neighbours");
    for (int i = count - 1; i >= 0; i--)
        result[i] = hits.pop().id;
}
} // namespace geometry
