// Test conservative tube radii and derive outward corrections for close approaches.
#include "contact.hpp"
#include <algorithm>
#include <cmath>

namespace hair::contact {
using namespace geometry;
namespace {
double clamp(double t) { return std::clamp(t, 0., 1.); }
} // namespace
V nearest(V p, const Face &t) {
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
Pair closest(const Face &f, V a, V b, double ceiling) {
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
bool touches(const Face &f, V a, V b, double radius, bool exits, Push &first, Push &second) {
    if (exits && !f.raised)
        return false;
    double x = dot(a - f.a, f.out), y = dot(b - f.a, f.out);
    if (std::min(x, y) > radius || std::max(x, y) < -radius)
        return false;
    // A real crossing through a face interior need not approach an edge.
    if ((x <= 0 && y >= 0) || (y <= 0 && x >= 0)) {
        if (x != y) {
            V p = a + (b - a) * (x / (x - y));
            if (dot(cross(f.b - f.a, p - f.a), f.n) >= 0 && dot(cross(f.c - f.b, p - f.b), f.n) >= 0 &&
                dot(cross(f.a - f.c, p - f.c), f.n) >= 0) {
                push(first, f.out, radius - x + .001);
                push(second, f.out, radius - y + .001);
                return true;
            }
        }
    }
    auto pair = closest(f, a, b, radius * radius);
    if (pair.d2 >= radius * radius)
        return false;
    double d = std::sqrt(pair.d2);
    V n = d > 1e-10 && dot(pair.delta, f.out) > 0 ? pair.delta / d : f.out;
    double depth = radius - dot(n, pair.delta) + .001;
    double t = pair.t, u = 1 - t;
    double correction = depth / (u * u + t * t);
    push(first, n, u * correction);
    push(second, n, t * correction);
    return true;
}
} // namespace hair::contact
