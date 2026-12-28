// Build scalp neighborhoods and transport strand displacement across views.
#include "core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <numeric>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
struct Node {
    std::array<double, 3> low, high;
    int begin, end, child = -1;
    double bound(const double *p) const {
        double d = 0;
        for (int j = 0; j < 3; ++j) {
            double delta = std::max({0., low[j] - p[j], p[j] - high[j]});
            d += delta * delta;
        }
        return d;
    }
};
struct Best {
    double d[6];
    int index[6];
    explicit Best() {
        std::fill_n(d, 6, INFINITY);
        std::fill_n(index, 6, INT32_MAX);
    }
    void consider(double x, int id) {
        if (x > d[5])
            return;
        int i = 5;
        while (i > 0 && (x < d[i - 1] || (x == d[i - 1] && id < index[i - 1]))) {
            d[i] = d[i - 1];
            index[i] = index[i - 1];
            --i;
        }
        if (i < 5 || x < d[i] || id < index[i]) {
            d[i] = x;
            index[i] = id;
        }
    }
};
struct Scalp {
    int size;
    std::vector<Node> nodes;
    std::vector<int> ids;
    std::vector<double> points;
    explicit Scalp(int n, const double *p) : size(n), nodes(1), ids(n), points(p, p + 3 * n) {
        for (double x : points)
            require(std::isfinite(x) && std::abs(x) < 1e10, "invalid scalp position");
        std::iota(ids.begin(), ids.end(), 0);
        build(0, 0, n);
    }
    void build(int node, int begin, int end) {
        Node box{};
        box.begin = begin;
        box.end = end;
        box.low.fill(INFINITY);
        box.high.fill(-INFINITY);
        for (int i = begin; i < end; ++i)
            for (int k = 0; k < 3; ++k) {
                double v = points[ids[i] * 3 + k];
                box.low[k] = std::min(box.low[k], v);
                box.high[k] = std::max(box.high[k], v);
            }
        if (end - begin > 16) {
            int axis = 0;
            for (int j = 1; j < 3; ++j)
                if (box.high[j] - box.low[j] > box.high[axis] - box.low[axis])
                    axis = j;
            int mid = (begin + end) / 2;
            std::nth_element(ids.begin() + begin, ids.begin() + mid, ids.begin() + end,
                             [&](int a, int b) { return points[3 * a + axis] < points[3 * b + axis]; });
            box.child = int(nodes.size());
            nodes.resize(nodes.size() + 2);
            build(box.child, begin, mid);
            build(box.child + 1, mid, end);
        }
        nodes[node] = box;
    }
    void visit(int index, const double *q, Best &best) const {
        auto &box = nodes[index];
        if (box.child < 0) {
            for (int i = box.begin; i < box.end; ++i) {
                auto p = points.data() + ids[i] * 3;
                double x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2];
                best.consider(x * x + y * y + z * z, ids[i]);
            }
        } else {
            int a = box.child, b = a + 1;
            double x = nodes[a].bound(q), y = nodes[b].bound(q);
            if (x > y) {
                std::swap(a, b);
                std::swap(x, y);
            }
            if (x <= best.d[5])
                visit(a, q, best);
            if (y <= best.d[5])
                visit(b, q, best);
        }
    }
};
} // namespace
extern "C" int ll_scalp(int n, const double *points, void **handle) {
    return checked([&] {
        require(n >= 6 && n < INT32_MAX / 3 && points && handle, "invalid scalp");
        *handle = new Scalp(n, points);
    });
}
extern "C" void ll_drop_scalp(void *handle) { delete static_cast<Scalp *>(handle); }

// For eyelashes and teeth the solver needs inverse-distance weights, unlike
// scalp transfer's uniform average. Return the same stable neighbours.
extern "C" int ll_near6(int n, const double *xyz, int count, const double *query, int *indices) {
    return checked([&] {
        require(n >= 6 && n < INT32_MAX / 3 && count > 0 && count < INT32_MAX / 6 && xyz && query && indices,
                "invalid neighbour geometry");
        Scalp tree(n, xyz);
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < 3; ++j)
                require(std::abs(query[3 * i + j]) < 1e10, "invalid neighbour query");
            Best best;
            tree.visit(0, query + 3 * i, best);
            std::copy_n(best.index, 6, indices + 6 * i);
        }
    });
}

// Mirror across the sagittal plane. Resolve coincident seam vertices by
// original index so the result does not depend on tree partition order.
extern "C" int ll_mirror(int n, const double *xyz, int *ids) {
    return checked([&] {
        require(n > 0 && n < INT32_MAX / 3 && xyz && ids, "invalid mirror geometry");
        Scalp tree(n, xyz);
        auto block = [&](int b) {
            for (int i = b * 256; i < std::min(n, (b + 1) * 256); ++i) {
                double point[] = {-xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
                Best best;
                tree.visit(0, point, best);
                ids[i] = best.index[0];
            }
        };
        int blocks = (n + 255) / 256;
#ifdef __APPLE__
        dispatch_apply_f(blocks, DISPATCH_APPLY_AUTO, &block,
                         [](void *f, size_t k) { (*static_cast<decltype(block) *>(f))(int(k)); });
#else
        for (int i = 0; i < blocks; ++i)
            block(i);
#endif
    });
}

// One exact 6-neighbour query per sample shared across every photographed
// pose. Points fully inside the bun move with the skull and need no search.
extern "C" int ll_carry(void *handle, int n, int views, int count, const double *delta, const double *q,
                        const double *weights, double *out) {
    return checked([&] {
        auto tree = static_cast<const Scalp *>(handle);
        require(tree && tree->size == n && views > 0 && views <= 16 && count > 0 && count < INT32_MAX / 3 &&
                    delta && q && out,
                "invalid hair projection");
        for (int i = 0; i < count * 3; ++i)
            require(std::isfinite(q[i]) && std::abs(q[i]) < 1e10, "invalid strand point");
        auto block = [&](int b) {
            for (int i = b * 256; i < std::min(count, (b + 1) * 256); ++i) {
                auto p = q + i * 3;
                double weight = weights ? weights[i] : 1;
                Best best;
                if (weight != 0)
                    tree->visit(0, p, best);
                for (int j = 0; j < views; ++j) {
                    auto v = delta + size_t(n) * 3 * j;
                    auto dest = out + (size_t(count) * j + i) * 3;
                    double move[3] = {};
                    if (weight != 0)
                        for (int k : best.index)
                            for (int axis = 0; axis < 3; ++axis)
                                move[axis] += v[k * 3 + axis];
                    for (int axis = 0; axis < 3; ++axis)
                        dest[axis] = p[axis] + (move[axis] / 6) * weight;
                }
            }
        };
        int blocks = (count + 255) / 256;
#ifdef __APPLE__
        dispatch_apply_f(blocks, DISPATCH_APPLY_AUTO, &block,
                         [](void *f, size_t k) { (*static_cast<decltype(block) *>(f))(int(k)); });
#else
        for (int i = 0; i < blocks; ++i)
            block(i);
#endif
    });
}
