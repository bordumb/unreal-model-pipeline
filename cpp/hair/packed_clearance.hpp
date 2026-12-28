// Preflight the actual packed strand triangles against oriented obstacles (C++20, standalone).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>
#include <limits>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

namespace hair::packed {
struct Point {
    double x, y, z;
    double operator[](int i) const { return i ? i == 1 ? y : z : x; }
};
enum class Surface { Obstacle, Scalp };
// Vertices in body XYZ centimetres. way = -1 reverses the outward face normal.
// Label only known hair-bearing scalp. Eyeballs, ears and clothing remain obstacles.
struct Triangle {
    Point a, b, c;
    Surface surface = Surface::Obstacle;
    int way = 1;
};
enum Flag : std::uint8_t { Center = 1, Tube = 2, Inside = 4, RootExit = 8 };
struct Report {
    std::vector<std::uint8_t> flags;
    std::size_t rejected = 0;
    bool ok() const { return !flags.empty() && !rejected; }
};
namespace detail {
using V = Point;
inline V operator-(V a, V b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline V operator+(V a, V b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline V operator*(V a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
inline V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
struct Box {
    double low[3]{INFINITY, INFINITY, INFINITY}, high[3]{-INFINITY, -INFINITY, -INFINITY};
    void add(V v) {
        for (int j = 0; j < 3; j++) {
            low[j] = std::min(low[j], v[j]);
            high[j] = std::max(high[j], v[j]);
        }
    }
    bool intersects(const Box &q) const {
        return !(high[0] < q.low[0] || q.high[0] < low[0] || high[1] < q.low[1] || q.high[1] < low[1] ||
                 high[2] < q.low[2] || q.high[2] < low[2]);
    }
    bool ray(V p, V r, double far) const {
        double close = 0;
        for (int j = 0; j < 3; j++) {
            double a = (low[j] - p[j]) / r[j], b = (high[j] - p[j]) / r[j];
            close = std::max(close, std::min(a, b));
            far = std::min(far, std::max(a, b));
        }
        return far >= close;
    }
};
struct T {
    V a, b, c, n, mid;
    Surface surface;
    Box box;
    double sign;
    double plane(V p) const { return dot(p - a, n); }
    bool covers(V p) const {
        const double tol = -1e-10 * dot(n, n);
        return dot(cross(b - a, p - a), n) >= tol && dot(cross(c - b, p - b), n) >= tol &&
               dot(cross(a - c, p - c), n) >= tol;
    }
    bool crosses(V x, V y) const {
        auto s = plane(x), t = plane(y);
        if ((s < 0 && t < 0) || (s > 0 && t > 0))
            return false;
        if (s == t) {
            double low = 0, high = 1;
            auto side = [&](V u, V v) {
                double a = dot(cross(v - u, x - u), n), b = dot(cross(v - u, y - u), n);
                if (a < 0 && b < 0)
                    return false;
                if (a < 0)
                    low = std::max(low, a / (a - b));
                if (b < 0)
                    high = std::min(high, a / (a - b));
                return low <= high;
            };
            return side(a, b) && side(b, c) && side(c, a);
        }
        return covers(x + (y - x) * (s / (s - t)));
    }
};
inline bool apart(V axis, const T &p, const T &q) {
    double a = dot(p.a, axis), b = dot(p.b, axis), c = dot(p.c, axis);
    double d = dot(q.a, axis), e = dot(q.b, axis), f = dot(q.c, axis);
    return std::max({a, b, c}) < std::min({d, e, f}) || std::max({d, e, f}) < std::min({a, b, c});
}
inline bool overlap(const T &p, V a, V b, V c) {
    auto d = p.plane(a), e = p.plane(b), f = p.plane(c);
    if (std::min({d, e, f}) > 0 || std::max({d, e, f}) < 0)
        return false;
    T q{a, b, c, cross(b - a, c - a), {}, Surface::Obstacle, {}, 1};
    if (dot(q.n, q.n) == 0 || apart(q.n, p, q))
        return false;
    // Separating axes for triangle-triangle contact, including coplanar edges.
    for (auto x : {p.b - p.a, p.c - p.b, p.a - p.c})
        for (auto y : {q.b - q.a, q.c - q.b, q.a - q.c})
            if (apart(cross(x, y), p, q))
                return false;
    {
        for (auto x : {p.b - p.a, p.c - p.b, p.a - p.c, q.b - q.a, q.c - q.b, q.a - q.c})
            if (apart(cross(p.n, x), p, q))
                return false;
    }
    return true;
}
struct Node {
    int a, b, left, right;
    Box box;
};
struct Index {
    std::vector<T> tris;
    std::vector<Node> nodes;
    int build(int a, int b) {
        int i = nodes.size();
        nodes.emplace_back();
        Node node{a, b, -1, -1, {}};
        for (int j = a; j < b; j++) {
            auto &t = tris[j];
            node.box.add(t.a);
            node.box.add(t.b);
            node.box.add(t.c);
        }
        int axis = 0;
        auto len = [&](int p) { return node.box.high[p] - node.box.low[p]; };
        if (len(1) > len(axis))
            axis = 1;
        if (len(2) > len(axis))
            axis = 2;
        if (b - a > 5) {
            int mid = (a + b) / 2;
            std::nth_element(tris.begin() + a, tris.begin() + mid, tris.begin() + b,
                             [&](auto &t, auto &q) { return t.mid[axis] < q.mid[axis]; });
            node.left = build(a, mid);
            node.right = build(mid, b);
        }
        nodes[i] = node;
        return i;
    }
    template <class Fn> void nearby(int id, const Box &candidate, const Fn &fn) const {
        auto &node = nodes[id];
        if (!candidate.intersects(node.box))
            return;
        if (node.left < 0) {
            for (int j = node.a; j < node.b; j++)
                if (tris[j].box.intersects(candidate))
                    fn(tris[j]);
            return;
        }
        nearby(node.left, candidate, fn);
        nearby(node.right, candidate, fn);
    }
    void ray(int id, V p, V d, double &far, bool &exits) const {
        auto &node = nodes[id];
        if (!node.box.ray(p, d, far))
            return;
        if (node.left < 0) {
            for (int j = node.a; j < node.b; j++) {
                auto &t = tris[j];
                auto den = dot(d, t.n);
                if (den == 0)
                    continue;
                double a = -t.plane(p) / den;
                if (a > 0 && a < far && t.covers(p + d * a)) {
                    far = a;
                    exits = den * t.sign > 0;
                }
            }
            return;
        }
        ray(node.left, p, d, far, exits);
        ray(node.right, p, d, far, exits);
    }
    // Six consistent first exits detect buried strands. Open surfaces may
    // have missing faces, so a negative probe is not a watertightness proof.
    bool inside(V p) const {
        for (V direction : {V{.0111, .0143, 1}, V{1, .0287, .0571}, V{.0341, 1, .0199}})
            for (int sign : {1, -1}) {
                double far = INFINITY;
                bool exits = false;
                ray(0, p, direction * sign, far, exits);
                if (!exits)
                    return false;
            }
        return true;
    }
};
using Ring = std::array<V, 3>;
inline V center(const Ring &r) {
    return (r[0] + r[1] + r[2]) * (1. / 3);
}
inline void check(bool valid, const char *reason) {
    if (!valid)
        throw std::invalid_argument(reason);
}
inline void finite(V p) {
    for (double v : {p.x, p.y, p.z})
        check(std::isfinite(v) && std::abs(v) < 1.e10, "invalid packed coordinate");
}
inline void area(V a, V b, V c) {
    auto n = cross(b - a, c - a);
    check(dot(n, n) > 0, "degenerate packed triangle");
}
inline bool exiting(const T &t, V from, V to, const Ring &next) {
    if (t.surface != Surface::Scalp || dot(t.n, to - from) * t.sign <= 0)
        return false;
    for (auto v : next)
        if (t.plane(v) * t.sign <= 0)
            return false;
    return true;
}
} // namespace detail

class Verifier {
    detail::Index tree;
    using U = std::uint32_t;

  public:
    explicit Verifier(std::span<const Triangle> faces) {
        using namespace detail;
        check(!faces.empty() && faces.size() <= std::numeric_limits<int>::max() / 2,
              "invalid obstacle count");
        tree.tris.reserve(faces.size());
        for (const auto &f : faces) {
            check(f.way == 1 || f.way == -1, "invalid obstacle orientation");
            check(f.surface == Surface::Obstacle || f.surface == Surface::Scalp, "invalid surface label");
            auto a = f.a, b = f.b, c = f.c;
            finite(a);
            finite(b);
            finite(c);
            area(a, b, c);
            T t{a, b, c, cross(b - a, c - a), a + b + c, f.surface, {}, double(f.way)};
            t.box.add(a);
            t.box.add(b);
            t.box.add(c);
            tree.tris.push_back(t);
        }
        tree.build(0, int(tree.tris.size()));
    }

    // One packed glTF primitive. xyz is float32 XZY in metres. starts contains
    // RING offsets, beginning at zero and ending at xyz.size()/9. Each ring
    // has three vertices. Every pair of rings has six wound side triangles.
    [[nodiscard]] Report inspect(std::span<const float> xyz, std::span<const U> indices,
                                 std::span<const U> starts) const {
        using namespace detail;
        check(!tree.nodes.empty(), "empty obstacle index");
        check(!xyz.empty() && xyz.size() % 9 == 0 && xyz.size() / 3 <= std::numeric_limits<U>::max(),
              "invalid packed positions");
        const auto rings = xyz.size() / 9;
        check(starts.size() >= 2 && starts.size() <= rings / 2 + 1 && starts.front() == 0 &&
                  starts.back() == rings,
              "invalid packed ring range");
        for (std::size_t i = 1; i < starts.size(); i++)
            check(starts[i] <= rings && starts[i] > starts[i - 1] && starts[i] - starts[i - 1] >= 2,
                  "invalid packed strand length");
        check(indices.size() % 18 == 0 && indices.size() / 18 == rings - (starts.size() - 1),
              "invalid packed index count");
        auto read = [&](U j) {
            Ring ring;
            for (int k = 0; k < 3; k++) {
                auto p = xyz.data() + std::size_t(j) * 9 + 3 * k;
                ring[k] = {p[0] * 100., p[2] * 100., p[1] * 100.};
                finite(ring[k]);
            }
            area(ring[0], ring[1], ring[2]);
            return ring;
        };
        Report result;
        result.flags.resize(starts.size() - 1);
        std::size_t at = 0;
        for (std::size_t i = 0; i < result.flags.size(); i++) {
            auto &flag = result.flags[i];
            U first = starts[i], end = starts[i + 1];
            auto prev = read(first);
            for (U j = first; j + 1 < end; j++) {
                auto next = read(j + 1);
                Box box;
                for (int k = 0; k < 3; k++) {
                    box.add(prev[k]);
                    box.add(next[k]);
                    int l = (k + 1) % 3;
                    U a = 3 * j + k, b = 3 * j + l;
                    for (U id : {b, a + 3, a, b + 3, a + 3, b})
                        check(indices[at++] == id, "wrong packed strand order or winding");
                    area(prev[l], next[k], prev[k]);
                    area(next[l], next[k], prev[l]);
                }
                V from = center(prev), to = center(next);
                tree.nearby(0, box, [&](const T &t) {
                    bool exit = j == first && exiting(t, from, to, next);
                    if (t.crosses(from, to))
                        flag |= exit ? RootExit : Center;
                    for (int k = 0; k < 3; k++) {
                        int l = (k + 1) % 3;
                        if (overlap(t, prev[l], next[k], prev[k]) || overlap(t, next[l], next[k], prev[l])) {
                            flag |= exit ? RootExit : Tube;
                            break;
                        }
                    }
                });
                if (j == first || j + 1 == first + (end - first) / 2 || j + 2 == end) {
                    if (tree.inside(to))
                        flag |= Inside;
                    if (j == first)
                        for (auto corner : next)
                            if (tree.inside(corner))
                                flag |= Inside;
                }
                prev = next;
            }
            if (flag & (Center | Tube | Inside))
                result.rejected++;
        }
        return result;
    }
    void verify(std::span<const float> xyz, std::span<const U> indices, std::span<const U> starts) const {
        auto result = inspect(xyz, indices, starts);
        if (!result.ok())
            throw std::runtime_error(std::to_string(result.rejected) + " packed strands failed clearance");
    }
};
} // namespace hair::packed
