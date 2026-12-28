// Transform strand geometry and emit per-point width and colour.
#include "core/core.h"
#include "core/vector.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
using V = std::array<double, 3>;
using geometry::cross;
V unit(V a) {
    double r = std::max(1e-9, geometry::length(a));
    for (auto &x : a)
        x /= r;
    return a;
}
} // namespace
// Write directly into the final glTF attribute buffers. No temporary
// triangle meshes or concatenated double-precision copies are needed.
extern "C" int ll_strands(int count, int steps, int per_point, int start, const double *points,
                          const double *width, const double *shade, const double *random, float *xyz,
                          float *normal, float *uv, float *colour, uint32_t *indices) {
    return checked([&] {
        require(count >= 0 && steps >= 2 && start >= 0 && int64_t(count) * steps <= INT32_MAX / 18 &&
                    int64_t(start) + 3LL * count * steps <= INT32_MAX && points && width && shade && random &&
                    xyz && normal && uv && colour && indices,
                "bad strand buffer");
        auto one = [&](int hair) {
            auto point = points + hair * steps * 3;
            V ref{};
            for (int j = 0; j < steps; ++j) {
                double t = double(j) / (steps - 1);
                auto left = point + 3 * std::max(j - 1, 0), right = point + 3 * std::min(j + 1, steps - 1);
                V tangent = unit({right[0] - left[0], right[1] - left[1], right[2] - left[2]});
                if (!j)
                    ref = std::abs(tangent[2]) < .9 ? V{0, 0, 1} : V{1, 0, 0};
                V a = unit(cross(tangent, ref)), b = cross(tangent, a);
                double taper = std::max(0., t * 2 - 1);
                double size = .5 * width[hair] * (1 - .75 * taper * std::sqrt(taper));
                int base = (hair * steps + j) * 3;
                auto tint = shade + (per_point ? base : hair * 3);
                for (int side = 0; side < 3; ++side) {
                    constexpr double cosine[] = {1, -.5, -.5},
                                     sine[] = {0, .8660254037844386, -.8660254037844386};
                    int id = base + side;
                    for (int axis = 0; axis < 3; axis++) {
                        int k = axis == 0 ? 0 : 3 - axis;
                        xyz[id * 3 + axis] = float(
                            (point[3 * j + k] + size * (cosine[side] * a[k] + sine[side] * b[k])) * .01);
                        normal[id * 3 + axis] = float(-tangent[k]);
                        colour[id * 4 + axis] = float(std::sqrt(std::clamp(tint[axis], 0., 1.)));
                    }
                    colour[id * 4 + 3] = 1;
                    uv[id * 2] = float(t);
                    uv[id * 2 + 1] = float(random[hair]);
                    if (j + 1 < steps) {
                        uint32_t u = start + id, v = start + base + (side + 1) % 3;
                        auto dest = indices + ((hair * (steps - 1) + j) * 3 + side) * 6;
                        // The change from Z up to Y up reverses winding.
                        dest[0] = v;
                        dest[1] = u + 3;
                        dest[2] = u;
                        dest[3] = v + 3;
                        dest[4] = u + 3;
                        dest[5] = v;
                    }
                }
            }
        };
#ifdef __APPLE__
        dispatch_apply_f(count, DISPATCH_APPLY_AUTO, &one,
                         [](void *f, size_t i) { (*static_cast<decltype(one) *>(f))(int(i)); });
#else
        for (int i = 0; i < count; ++i)
            one(i);
#endif
    });
}

// Project only accepted strand samples. Stream the nearest depth into one image
// across all mesh pieces, avoiding a full array of projected coordinates.
extern "C" int ll_grain_depth(int count, int width, int height, const double *points,
                              const double *camera, double *surface) {
    return checked([&] {
        require(count >= 0 && width > 0 && height > 0 && int64_t(width) * height <= INT32_MAX &&
                    points && camera && surface && camera[14] > 0,
                "invalid strand depth projection");
        auto axes = camera + 3;
        for (int i = 0; i < count; ++i, points += 3) {
            double x = points[0] - camera[0], y = points[1] - camera[1], z = points[2] - camera[2];
            auto project = [&](int k) { return x * axes[k] + y * axes[k + 1] + z * axes[k + 2]; };
            double depth = project(6);
            if (!(depth > 0))
                continue;
            double u = std::nearbyint(camera[12] + camera[14] * project(0) / depth);
            double v = std::nearbyint(camera[13] + camera[14] * project(3) / depth);
            if (u >= 0 && u < width && v >= 0 && v < height) {
                auto &pixel = surface[int(v) * width + int(u)];
                pixel = std::min(pixel, depth);
            }
        }
    });
}
