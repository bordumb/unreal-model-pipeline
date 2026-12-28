// Intersect polylines with oriented triangles and steer scalp tangents around ears.
#include "solid.hpp"
#include "contact.hpp"
#include "core/ordered_neighbors.hpp"
#include "core/core.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace hair {
namespace {
using namespace geometry;
using V = Solid::V;
using Triangle = Solid::Triangle;
using contact::Face;
struct Box {
    V lo, hi;
    void add(V p) {
        for (int i = 0; i < 3; i++) {
            lo[i] = std::min(lo[i], p[i]);
            hi[i] = std::max(hi[i], p[i]);
        }
    }
    bool overlaps(const Box &b) const {
        for (int i = 0; i < 3; i++)
            if (lo[i] > b.hi[i] || hi[i] < b.lo[i])
                return false;
        return true;
    }
    int axis() const {
        int j = 0;
        for (int i = 1; i < 3; i++)
            if (hi[i] - lo[i] > hi[j] - lo[j])
                j = i;
        return j;
    }
};
V unit(V x) { return x / std::max(length(x), 1e-9); }
double clamp(double x) { return std::clamp(x, 0., 1.); }
// Clip against three projected half-planes. An isolated contact also counts,
// including a shared edge. Separation from the plane is checked first.
bool coplanar(const Face &f, V a, V b) {
    int j = 0;
    for (int i = 1; i < 3; i++)
        if (std::abs(f.n[i]) > std::abs(f.n[j]))
            j = i;
    int x = (j + 1) % 3, y = (j + 2) % 3;
    double begin = 0, end = 1;
    auto inside = [&](V p, V q) {
        auto side = [&](V r) {
            return ((q[x] - p[x]) * (r[y] - p[y]) - (q[y] - p[y]) * (r[x] - p[x])) / f.n[j];
        };
        double s = side(a), t = side(b);
        if (s < -1e-9 && t < -1e-9)
            return false;
        if (s < -1e-9)
            begin = std::max(begin, s / (s - t));
        if (t < -1e-9)
            end = std::min(end, s / (s - t));
        return begin <= end + 1e-12;
    };
    return inside(f.a, f.b) && inside(f.b, f.c) && inside(f.c, f.a);
}
bool intersects(const Face &f, V a, V b, bool root) {
    V go = b - a, e = f.b - f.a, g = f.c - f.a, h = cross(go, g), q = a - f.a;
    double determinant = dot(e, h);
    if (std::abs(determinant) < 1e-12) {
        double d0 = dot(q, f.n), d1 = dot(b - f.a, f.n);
        // A fixed determinant cutoff also catches short genuine crossings.
        // Bound the signed-distance cancellation separately at each endpoint.
        auto near = [&](double d, V v) {
            double mag = 0;
            for (int i = 0; i < 3; i++)
                mag += std::abs(v[i] * f.n[i]);
            return std::abs(d) <= 32 * std::numeric_limits<double>::epsilon() * mag;
        };
        if (near(d0, q) && near(d1, b - f.a))
            return coplanar(f, a, b);
        if ((d0 > 0 && d1 > 0) || (d0 < 0 && d1 < 0))
            return false;
        if (root && dot(go, f.out) > 0)
            return false;
        if (d0 == d1)
            return false;
        V hit = a + go * (d0 / (d0 - d1));
        return coplanar(f, hit, hit);
    }
    if (root && dot(go, f.out) > 0)
        return false;
    double u = dot(q, h) / determinant;
    if (u < -1e-9 || u > 1 + 2e-9)
        return false;
    auto r = cross(q, e);
    double v = dot(go, r) / determinant;
    if (v < -1e-9 || u + v > 1 + 1e-9)
        return false;
    double t = dot(g, r) / determinant;
    return t >= 0 && t <= 1;
}
struct Centers {
    std::vector<V> points;
    std::vector<int> faces;
    std::unique_ptr<OrderedNeighbors> tree;
    void init() {
        if (!points.empty())
            tree = std::make_unique<OrderedNeighbors>(points, 16);
    }
    template <size_t K> std::span<int> find(V p, std::array<int, K> &ids) const {
        auto result = std::span<int>(ids).first(std::min(K, points.size()));
        tree->query(p, result);
        return result;
    }
};
struct Node {
    Box box;
    int start = 0, count = 0, next = 0;
};
} // namespace

struct Solid::Surface {
    Centers skin, high;
    std::vector<Face> faces;
    std::vector<Node> nodes;
    std::vector<int> order;
    int split(int begin, int end, const std::vector<V> &centers) {
        int index = nodes.size();
        nodes.emplace_back();
        auto p = centers[order[begin]];
        Box extent{p, p}, bounds{p, p};
        for (int i = begin; i < end; i++) {
            const auto &f = faces[order[i]];
            bounds.add(f.a);
            bounds.add(f.b);
            bounds.add(f.c);
            extent.add(centers[order[i]]);
        }
        // Include the barycentric tolerance at triangle boundaries.
        for (int i = 0; i < 3; i++) {
            double pad = 4e-9 * (bounds.hi[i] - bounds.lo[i]) + 1e-11;
            bounds.lo[i] -= pad;
            bounds.hi[i] += pad;
        }
        int size = end - begin;
        if (size > 6) {
            int mid = begin + size / 2, axis = extent.axis();
            std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                             [&](int a, int b) { return centers[a][axis] < centers[b][axis]; });
            split(begin, mid, centers);
            split(mid, end, centers);
            size = 0;
        }
        nodes[index] = {bounds, begin, size, int(nodes.size())};
        return index;
    }
    explicit Surface(std::span<const Triangle> triangles) {
        require(triangles.size() <= INT_MAX / 2, "too many solid triangles");
        std::vector<V> centers;
        for (auto &t : triangles) {
            require(t.way == 1 || t.way == -1, "invalid triangle orientation");
            for (auto p : {t.a, t.b, t.c})
                for (double v : p)
                    require(std::isfinite(v) && std::abs(v) < 1e10, "invalid solid coordinate");
            auto n = cross(t.b - t.a, t.c - t.a);
            if (dot(n, n) == 0)
                continue;
            auto mid = (t.a + t.b + t.c) / 3;
            auto &index = t.raised ? high : skin;
            index.points.push_back(mid);
            index.faces.push_back(int(faces.size()));
            faces.push_back({t.a, t.b, t.c, n, unit(n * t.way), t.raised, t.scalp});
            centers.push_back(mid);
        }
        order.resize(faces.size());
        std::iota(order.begin(), order.end(), 0);
        if (!order.empty())
            split(0, order.size(), centers);
        skin.init();
        high.init();
    }
};
Solid::Solid(std::span<const Triangle> triangles) : mesh(std::make_shared<Surface>(triangles)) {}
double Solid::facing(std::span<const Triangle> triangles) {
    require(!triangles.empty(), "missing oriented solid");
    V center{}, normal{};
    double flux = 0;
    for (auto &t : triangles) {
        V s = t.a + t.b + t.c, n = cross(t.b - t.a, t.c - t.a);
        flux += dot(s, n);
        center = center + s;
        normal = normal + n;
    }
    return flux > dot(center, normal) / triangles.size() ? 1 : -1;
}
V Solid::past(V p, V n, V flow) const {
    auto &high = mesh->high;
    if (!high.tree)
        return flow;
    double total = 0, far = INFINITY;
    V beside{};
    std::array<int, 12> ids;
    for (int i : high.find(p, ids)) {
        double distance = length(p - high.points[i]);
        far = std::min(far, distance);
        double base = std::max(distance, .05), w = 1 / (base * base);
        beside = beside + high.points[i] * w;
        total += w;
    }
    auto flat = [&](V v) { return v - n * dot(v, n); };
    double close = clamp((1.4 - far) / (1.4 - .3));
    V out = unit(flat(p - beside / total)), along = cross(n, out);
    double into = std::min(dot(flow, out), 0.), side = dot(flow, along);
    double sign = std::abs(side) > .05 ? side : along[2];
    double way = (sign > 0) - (sign < 0);
    return unit(flat(flow - out * (close * into) - along * (close * into * .4 * way) +
                     out * (.35 * clamp(1 - far / .3))));
}
V Solid::lift(V p) const {
    auto &skin = mesh->skin;
    if (!skin.tree)
        return p;
    V foot{}, n{};
    double best = INFINITY;
    std::array<int, 8> ids;
    for (int i : skin.find(p, ids)) {
        auto &t = mesh->faces[skin.faces[i]];
        V q = nearest(p, t);
        double distance = length(p - q), base = std::max(distance, 1e-3);
        if (distance < best) {
            best = distance;
            foot = q;
        }
        n = n + t.out * (1 / (base * base));
    }
    n = unit(n);
    double h = dot(p - foot, n);
    return h < .02 && h > -1 ? foot + n * .03 : p;
}
int Solid::first(std::span<const V> line) const {
    const auto &m = *mesh;
    for (int j = 0; j + 1 < int(line.size()); j++) {
        V a = line[j], b = line[j + 1];
        Box segment{a, a};
        segment.add(b);
        for (int i = 0; i < int(m.nodes.size());) {
            auto &node = m.nodes[i];
            if (!segment.overlaps(node.box)) {
                i = node.next;
                continue;
            }
            for (int k = node.start; k < node.start + node.count; k++)
                if (intersects(m.faces[m.order[k]], a, b, !j && m.faces[m.order[k]].scalp))
                    return j;
            i++;
        }
    }
    return line.size();
}
// Open meshes cannot be classified by parity. Require coherent first exits
// from several axes, tolerating one pair of rays through an opening.
bool Solid::inside(V p) const {
    auto &m = *mesh;
    int votes = 0;
    for (V r : {V{.019, .053, 1}, V{1, .027, .091}, V{.027, 1, .029}})
        for (double sign : {1., -1.}) {
            V d = r * sign, inv{1 / d[0], 1 / d[1], 1 / d[2]};
            double far = INFINITY;
            bool exits = false;
            for (int i = 0; i < int(m.nodes.size());) {
                const auto &node = m.nodes[i];
                double lo = 0, hi = far;
                for (int j = 0; j < 3; j++) {
                    double a = (node.box.lo[j] - p[j]) * inv[j], b = (node.box.hi[j] - p[j]) * inv[j];
                    lo = std::max(lo, std::min(a, b));
                    hi = std::min(hi, std::max(a, b));
                }
                if (hi < lo) {
                    i = node.next;
                    continue;
                }
                for (int k = node.start; k < node.start + node.count; k++) {
                    auto &f = m.faces[m.order[k]];
                    double det = dot(d, f.n);
                    if (!det)
                        continue;
                    double t = dot(f.a - p, f.n) / det;
                    if (!(t > 0 && t < far))
                        continue;
                    V q = p + d * t;
                    if (dot(f.n, cross(f.b - f.a, q - f.a)) < 0 || dot(f.n, cross(f.c - f.b, q - f.b)) < 0 ||
                        dot(f.n, cross(f.a - f.c, q - f.c)) < 0)
                        continue;
                    exits = dot(f.out, d) > 0;
                    far = t;
                }
                ++i;
            }
            if (far < INFINITY) {
                if (!exits)
                    return false;
                ++votes;
            }
        }
    return votes >= 4;
}
// The convex hull of two rings is contained in their axis segment expanded
// by the larger radius. The taper only decreases towards the strand tip.
bool Solid::envelope(std::span<const V> line, double diameter, std::span<V> correction) const {
    const auto &m = *mesh;
    bool found = false;
    int n = line.size();
    for (int j = 0; j < n - 1; j++) {
        V a = line[j], b = line[j + 1];
        double t = std::max(0., 2. * j / (n - 1) - 1.);
        // cm. Extra clearance covers exported float32 vertex quantization.
        double radius = .5 * diameter * (1 - .75 * t * std::sqrt(t)) + .0002;
        Box segment{a, a};
        segment.add(b);
        for (int k = 0; k < 3; k++) {
            segment.lo[k] -= radius;
            segment.hi[k] += radius;
        }
        contact::Push left, right;
        for (int i = 0; i < int(m.nodes.size());) {
            auto &node = m.nodes[i];
            if (!segment.overlaps(node.box)) {
                i = node.next;
                continue;
            }
            for (int k = node.start; k < node.start + node.count; k++) {
                auto &face = m.faces[m.order[k]];
                bool exits =
                    !j && face.scalp && dot(b - a, face.out) > .0001 && dot(b - face.a, face.out) > radius;
                if (contact::touches(face, a, b, radius, exits, left, right)) {
                    found = true;
                    if (correction.empty())
                        return true;
                }
            }
            i++;
        }
        if (!correction.empty()) {
            auto move = [&](int u, contact::Push push) {
                if (u > 0 && push.depth > length(correction[u]))
                    correction[u] = push.direction * std::min(.25, push.depth);
            };
            move(j, left);
            move(j + 1, right);
        }
    }
    return found;
}
} // namespace hair
