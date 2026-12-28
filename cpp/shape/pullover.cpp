// A fitted, closed neckline for chest portraits. Coordinates are in the canonical body frame (cm).
#include "core/core.h"
#include "core/vector.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <vector>

namespace {
using namespace geometry;
using Point = Vec<3>;
struct Vertex {
    Point p, n;
    double depth;
};

Vertex crossing(Vertex a, Vertex b, double level) {
    double t = (level - a.depth) / (b.depth - a.depth);
    return {a.p + (b.p - a.p) * t, normal(a.n + (b.n - a.n) * t), level};
}
// Head and body have matching open hems but fitting moves the ends by a
// fraction of a millimetre. Offset them with one position and one normal.
void join(std::vector<int> &indices, const std::vector<Vertex> &v, int split) {
    std::map<std::pair<int, int>, int> count;
    for (size_t i = 0; i < indices.size(); i += 3)
        for (int j = 0; j < 3; ++j) {
            int a = indices[i+j], b = indices[i+(j+1)%3];
            require((a < split) == (b < split), "invalid garment component");
            ++count[std::minmax(a, b)];
        }
    std::set<int> head, body;
    for (auto &[pair, n] : count)
        if (n == 1) {
            auto &border = pair.first < split ? head : body;
            border.insert(pair.first);
            border.insert(pair.second);
        }
    std::map<int, int> twin;
    for (int a : head) {
        double best = .1 * .1; // one millimetre in canonical cm
        int match = -1;
        for (int b : body) {
            auto delta = v[a].p - v[b].p;
            double distance = dot(delta, delta);
            if (distance < best) {
                best = distance;
                match = b;
            }
        }
        require(match >= 0 && twin.emplace(match, a).second, "incomplete or ambiguous shoulder seam");
    }
    require(!twin.empty(), "no shoulder seam");
    for (auto &j : indices)
        if (auto it = twin.find(j); it != twin.end())
            j = it->second;
}
} // namespace

extern "C" int ll_sewn_pullover(int split, int count, const double *xyz, int faces, const int *tri,
                          double shoulder, int capacity, double *output, int *written) {
    return checked([&] {
        require(split >= 0 && split < count && count > 0 && faces > 0 && count < INT32_MAX / 3 && faces < INT32_MAX / 3 &&
                    xyz && tri && output && written && capacity >= 0 && capacity < INT32_MAX / 7 &&
                    std::isfinite(shoulder), "invalid pullover input");
        std::vector<Vertex> v(count);
        for (int i = 0; i < count; ++i) {
            auto &p = v[i].p;
            std::copy_n(xyz + 3 * i, 3, p.begin());
            // A flat cut can cross the same clavicle several times and leave
            // triangular holes. Curve up toward each shoulder (14 cm radius)
            // and bound the rise to 4 cm so the sleeves stay below the neck.
            const double rise = .035 * p[0] * p[0];
            v[i].depth = shoulder + 3.0 - .24 * p[1] + rise / std::hypot(1., rise / 4.) - p[2];
        }
        for (int i = 0; i < faces * 3; ++i)
            require(tri[i] >= 0 && tri[i] < count, "invalid pullover index");
        std::vector<int> sewn;
        if (split) {
            sewn.assign(tri, tri + 3 * faces);
            join(sewn, v, split);
            tri = sewn.data();
        }
        for (int i = 0; i < faces * 3; i += 3) {
            auto &a = v[tri[i]], &b = v[tri[i + 1]], &c = v[tri[i + 2]];
            auto n = cross(b.p - a.p, c.p - a.p);
            for (int k = i; k < i + 3; ++k)
                v[tri[k]].n = v[tri[k]].n + n;
        }
        for (auto &p : v)
            p.n = normal(p.n);
        int at = 0;
        auto emit = [&](Vertex p) {
            require(at < capacity, "pullover buffer too small");
            auto dst = output + 7 * at++;
            auto q = p.p + p.n * (.62 + .22 * std::max(0., 1 - p.depth / 1.6));
            std::copy_n(q.begin(), 3, dst);
            std::copy_n(p.n.begin(), 3, dst + 3);
            dst[6] = p.depth;
        };
        // Clip each triangle exactly at the neck instead of dropping a whole row of triangles.
        for (int i = 0; i < faces * 3; i += 3) {
            Vertex poly[4];
            int n = 0;
            for (int j = 0; j < 3; ++j) {
                auto &a = v[tri[i+j]], &b = v[tri[i+(j+1)%3]];
                if (a.depth >= 0)
                    poly[n++] = a;
                if ((a.depth < 0) != (b.depth < 0))
                    poly[n++] = crossing(a, b, 0);
            }
            for (int j = 2; j < n; ++j) {
                emit(poly[0]);
                emit(poly[j-1]);
                emit(poly[j]);
            }
        }
        *written = at;
    });
}
