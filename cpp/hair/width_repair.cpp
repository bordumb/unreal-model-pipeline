// Audit and correct one fitted rest or posed frame through a standalone ctypes ABI.
#include "packed_clearance.hpp"
#include <cstdio>
#include <memory>
#include <climits>
namespace {
using namespace hair::packed;
using namespace hair::packed::detail;
using U = std::uint32_t;
using B = std::uint8_t;
using I = std::int32_t;
struct Push {
    double depth = 0.;
    V direction{};
};
double length(V p) {
    return std::sqrt(dot(p, p));
}
V read(const double *ptr) {
    V v{ptr[0], ptr[1], ptr[2]};
    finite(v);
    return v;
}
thread_local char error[256];
template <class F> int attempt(F fn) noexcept {
    error[0] = 0;
    try {
        fn();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unknown width repair failure");
    }
    return -1;
}
namespace {
double clamp(double t) {
    return std::clamp(t, 0., 1.);
}
} // namespace
V nearest(V p, const T &t) {
    auto ab = t.b - t.a, ac = t.c - t.a, ap = p - t.a;
    double aa = dot(ab, ab), bb = dot(ac, ac), mixed = dot(ab, ac), d = dot(ab, ap), e = dot(ac, ap);
    double det = aa * bb - mixed * mixed;
    if (det > 0) {
        double v = (bb * d - mixed * e) / det, w = (aa * e - mixed * d) / det;
        if (v >= 0 && w >= 0 && v + w <= 1)
            return t.a + ab * v + ac * w;
    }
    double best = INFINITY;
    V at{};
    auto edge = [&](V x, V y) {
        auto delta = y - x;
        auto q = x + delta * clamp(dot(p - x, delta) / std::max(dot(delta, delta), 1e-15));
        double r = dot(q - p, q - p);
        if (r < best) {
            at = q;
            best = r;
        }
    };
    edge(t.a, t.b);
    edge(t.b, t.c);
    edge(t.c, t.a);
    return at;
}

namespace {
struct Pair {
    V delta;
    double t, d2;
    void take(V v, double u) {
        double a = dot(v, v);
        if (a < d2) {
            delta = v;
            t = u;
            d2 = a;
        }
    }
};
Pair closest(const T &f, V a, V b, double ceiling) {
    Pair best{{}, 0, ceiling};
    best.take(a - nearest(a, f), 0);
    best.take(b - nearest(b, f), 1);
    V e = b - a;
    double ee = dot(e, e);
    if (!ee)
        return best;
    // With disjoint segment and triangle the minimum is at a segment
    // endpoint or alongside an edge, including either of its vertices.
    auto edge = [&](V x, V y) {
        V g = y - x, h = a - x;
        double eg = dot(e, g), gg = dot(g, g), eh = dot(e, h), gh = dot(g, h);
        if (!gg)
            return;
        double d = ee * gg - eg * eg;
        double t = d > 0 ? clamp((eg * gh - gg * eh) / d) : 0;
        double u = clamp((gh + eg * t) / gg);
        t = clamp((eg * u - eh) / ee);
        best.take(h + e * t - g * u, t);
    };
    edge(f.a, f.b);
    edge(f.b, f.c);
    edge(f.c, f.a);
    return best;
}
void push(Push &p, V n, double depth) {
    if (depth > p.depth)
        p = {depth, n};
}
} // namespace
bool touches(const T &f, V a, V b, double radius, Push &first, Push &second) {

    V norm = f.n * (f.sign / length(f.n));
    double x = dot(a - f.a, norm), y = dot(b - f.a, norm);
    if (std::min(x, y) > radius || std::max(x, y) < -radius)
        return false;
    // A real crossing through a face interior need not approach an edge.
    if ((x <= 0 && y >= 0) || (y <= 0 && x >= 0)) {
        if (x != y) {
            V p = a + (b - a) * (x / (x - y));
            if (dot(cross(f.b - f.a, p - f.a), f.n) >= 0 && dot(cross(f.c - f.b, p - f.b), f.n) >= 0 &&
                dot(cross(f.a - f.c, p - f.c), f.n) >= 0) {
                push(first, norm, radius - x + .001);
                push(second, norm, radius - y + .001);
                return true;
            }
        }
    }
    auto pair = closest(f, a, b, radius * radius);
    if (pair.d2 >= radius * radius)
        return false;
    double d = std::sqrt(pair.d2);
    V n = d > 1e-10 && dot(pair.delta, norm) > 0 ? pair.delta * (1. / d) : norm;
    double depth = radius - dot(n, pair.delta) + .001;
    double t = pair.t, u = 1 - t;
    double correction = depth / (u * u + t * t);
    push(first, n, u * correction);
    push(second, n, t * correction);
    return true;
}
struct Mesh {
    std::vector<Triangle> faces;
    Index index;
    Mesh(I count, const double *xyz, const I *way, const B *mask) {
        check(count > 0 && count <= INT_MAX / 9 && xyz && way, "invalid mesh");
        faces.reserve(count);
        index.tris.reserve(count);
        for (int i = 0; i < count; i++, xyz += 9) {
            check(way[i] == 1 || way[i] == -1, "invalid orientation");
            check(!mask || mask[i] < 2, "invalid scalp label");
            auto label = mask && mask[i] ? Surface::Scalp : Surface::Obstacle;
            V a = read(xyz), b = read(xyz + 3), c = read(xyz + 6);
            area(a, b, c);
            faces.push_back({a, b, c, label, way[i]});
            T f{a, b, c, cross(b - a, c - a), a + b + c, label, {}, double(way[i])};
            f.box.add(a);
            f.box.add(b);
            f.box.add(c);
            index.tris.push_back(f);
        }
        index.build(0, count);
    }
};
enum Status : B { clear, moved, buried, blocked, unresolved };
// Reserve space for the actual taper plus 2 microns for float32 quantization.
// The starting point is anchored. Scalp exits must clear the full next sphere.
B repair(const Index &index, std::span<V> line, std::span<Push> delta, double diameter, int passes) {
    int k = int(line.size());
    for (int turn = 0;; turn++) {
        std::fill(delta.begin(), delta.end(), Push{});
        bool hit = false, root = false;
        for (int j = 0; j + 1 < k; j++) {
            V a = line[j], b = line[j + 1];
            double t = std::max(0., 2. * j / (k - 1) - 1.);
            double radius = .5 * diameter * (1. - .75 * t * std::sqrt(t)) + .0002;
            Box box;
            box.add(a);
            box.add(b);
            for (int q = 0; q < 3; q++) {
                box.low[q] -= radius;
                box.high[q] += radius;
            }
            index.nearby(0, box, [&](const T &f) {
                if (!j && f.surface == Surface::Scalp && dot(b - a, f.n) * f.sign > 0 &&
                    f.plane(b) * f.sign > radius * length(f.n))
                    return;
                if (touches(f, a, b, radius, delta[j], delta[j + 1])) {
                    hit = true;
                    root |= !j;
                }
            });
        }
        if (!hit) {
            if (index.inside(line[1]) || index.inside(line[k / 2]) || index.inside(line.back()))
                return buried;
            return turn ? moved : clear;
        }
        if (turn == passes)
            return root ? blocked : unresolved;
        bool changed = false;
        for (int j = 1; j < k; j++)
            if (delta[j].depth > 1e-9) {
                line[j] = line[j] + delta[j].direction * std::min(.25, delta[j].depth);
                changed = true;
            }
        if (!changed)
            return root ? blocked : unresolved;
    }
}
} // namespace
extern "C" {
const char *pc_error() noexcept {
    return error;
}
void *pc_build(I count, const double *positions, const I *outward, const B *scalp) noexcept {
    Mesh *mesh = nullptr;
    attempt([&] { mesh = new Mesh(count, positions, outward, scalp); });
    return mesh;
}
void pc_free(void *index) noexcept {
    delete static_cast<Mesh *>(index);
}
// xyz and diameter in XYZ cm in the same coordinates as the obstacles.
// Keep 0 unchanged, 1 moved. Reject 2 buried, 3 blocked root, 4 unresolved.
// Recompute all poses after changing the rest positions. passes=0 audits only.
int pc_repair(const void *index, I n, I k, double *xyz, const double *diameter, B *flags, I passes) noexcept {
    return attempt([&] {
        check(index && n > 0 && k >= 2 && k <= 65536 && n <= INT_MAX / k / 3 && xyz && diameter && flags &&
                  passes >= 0 && passes <= 8,
              "invalid repair input");
        const auto &m = static_cast<const Mesh *>(index)->index;
        std::vector<V> line(k);
        std::vector<Push> delta(k);
        for (int i = 0; i < n; i++) {
            check(diameter[i] > 0 && diameter[i] < 10, "invalid diameter");
            for (int j = 0; j < k; j++)
                read(xyz + 3 * (i * k + j));
        }
        for (int i = 0; i < n; i++, xyz += 3 * k) {
            for (int j = 0; j < k; j++)
                line[j] = read(xyz + j * 3);
            flags[i] = repair(m, line, delta, diameter[i], passes);
            if (flags[i] == moved)
                for (int j = 1; j < k; j++)
                    for (int q = 0; q < 3; q++)
                        xyz[3 * j + q] = line[j][q];
        }
    });
}
// glTF vertex XYZ buffer is XZY metres. Obstacles must be in export XYZ cm.
// starts are ring offsets including terminal vertices/3. Keep iff (flags & 7)==0.
int pc_inspect(const void *index, I vertices, const float *xyz, I faces, const U *indices, I n,
               const U *starts, B *flags) noexcept {
    return attempt([&] {
        check(index && xyz && indices && starts && flags && vertices > 0 && faces > 0 && n > 0 &&
                  n <= vertices / 6,
              "invalid inspect input");
        auto result =
            Verifier(static_cast<const Mesh *>(index)->faces)
                .inspect({xyz, size_t(vertices) * 3}, {indices, size_t(faces) * 3}, {starts, size_t(n) + 1});
        std::copy(result.flags.begin(), result.flags.end(), flags);
    });
}
}
