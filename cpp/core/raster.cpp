// Rasterize indexed triangles into camera depth and face buffers.
#include "core.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
struct Triangle {
    double x, y, bx, by, cx, cy, area, za, zb, zc;
    int l, r, t, b;
    bool hit(int i, int j, double &best, double *weights) const {
        const double dx = i - x, dy = j - y;
        const double u = (dx * cy - dy * cx) / area;
        const double v = (bx * dy - by * dx) / area;
        const double s = 1 - u - v;
        if (s < -1e-6 || u < -1e-6 || v < -1e-6)
            return false;
        const double a = s / za, b = u / zb, c = v / zc;
        const double depth = 1 / (a + b + c);
        if (depth >= best)
            return false;
        best = depth;
        if (weights) {
            weights[0] = a * depth;
            weights[1] = b * depth;
            weights[2] = c * depth;
        }
        return true;
    }
};
} // namespace
extern "C" int ll_raster(int device, const char *path, int n, int w, int h, int xy32, const double *xy,
                         const double *z, const int32_t *order, int64_t *face, double *weight, double *depth,
                         Timing *time) {
    return checked([&] {
        require(time && n >= 0 && n <= INT32_MAX / 10 && w > 0 && h > 0 && int64_t(w) * h <= INT32_MAX / 3 &&
                    (!n || (z && xy && order)) && (face || depth),
                "invalid raster");
        auto start = Clock::now();
        *time = {};
        int pixels = w * h, cols = (w + 7) / 8, tiles = cols * ((h + 7) / 8);
        std::vector<Triangle> tris(n);
        std::vector<int> counts(tiles + 1), good;
        std::vector<float> packed(device ? 10 * n : 0);
        good.reserve(n);
        auto visit = [cols](const Triangle &tri, auto fn) {
            for (int y = tri.t / 8; y <= tri.b / 8; y++)
                for (int x = tri.l / 8; x <= tri.r / 8; x++)
                    fn(y * cols + x);
        };
        for (int k = 0; k < n; k++) {
            int id = order[k];
            require(id >= 0 && id < n, "invalid triangle id");
            const double *p = xy + 6 * id, *q = z + 3 * id;
            if (std::min({q[0], q[1], q[2]}) <= 1)
                continue;
            double x = p[0], y = p[1], bx = p[2] - x, by = p[3] - y, cx = p[4] - x, cy = p[5] - y;
            // UVs arrive as float32. The reference constructs their edge
            // vectors and determinant before promoting pixel offsets to double.
            if (xy32) {
                bx = float(bx);
                by = float(by);
                cx = float(cx);
                cy = float(cy);
            }
            double area = xy32 ? float(bx) * float(cy) - float(by) * float(cx) : bx * cy - by * cx;
            double l = std::floor(std::min({x, p[2], p[4]})), r = std::ceil(std::max({x, p[2], p[4]}));
            double t = std::floor(std::min({y, p[3], p[5]})), b = std::ceil(std::max({y, p[3], p[5]}));
            if (!std::isfinite(area) || std::abs(area) <= 1e-9 || l >= w || r < 0 || t >= h || b < 0)
                continue;
            Triangle &tri = tris[id];
            tri = {x,
                   y,
                   bx,
                   by,
                   cx,
                   cy,
                   area,
                   q[0],
                   q[1],
                   q[2],
                   int(std::max(0., l)),
                   int(std::min(w - 1., r)),
                   int(std::max(0., t)),
                   int(std::min(h - 1., b))};
            good.push_back(id);
            visit(tri, [&](int tile) { ++counts[tile + 1]; });
            if (device) {
                float *f = &packed[10 * id];
                f[0] = x;
                f[1] = y;
                f[2] = cy / area;
                f[3] = -cx / area;
                f[4] = -by / area;
                f[5] = bx / area;
                f[6] = 1 / q[0];
                f[7] = 1 / q[1];
                f[8] = 1 / q[2];
                // Bound cancellation from coordinate and determinant rounding.
                double norm = (std::abs(bx) + std::abs(by) + std::abs(cx) + std::abs(cy)) / std::abs(area);
                f[9] = float(2e-6 + 1e-6 * norm * (w + h + std::abs(x) + std::abs(y)));
            }
        }
        for (int k = 1; k <= tiles; k++) {
            require(counts[k] <= INT32_MAX - counts[k - 1], "excessive tile overlap");
            counts[k] += counts[k - 1];
        }
        std::vector<int> ids(counts.back()), pos = counts;
        for (int id : good)
            visit(tris[id], [&](int tile) { ids[pos[tile]++] = id; });
        std::vector<int> candidates;
        if (device && !good.empty()) {
            candidates.resize(pixels);
            Job job = {Raster,
                       pixels,
                       w,
                       h,
                       1,
                       0,
                       path,
                       {packed.data(), counts.data(), ids.data(), nullptr},
                       {packed.size() * 4, counts.size() * 4, ids.size() * 4, 0},
                       candidates.data(),
                       size_t(pixels) * 4};
            execute(device, job, *time);
        }
        auto block = [&](size_t row) {
            int begin = int(row) * 8, end = std::min(h, begin + 8);
            for (int tile = int(row) * cols; tile < int(row + 1) * cols; tile++) {
                int left = (tile % cols) * 8, right = std::min(w, left + 8);
                for (int y = begin; y < end; y++)
                    for (int x = left; x < right; x++) {
                        int i = y * w + x, chosen = -1;
                        double best = std::numeric_limits<double>::infinity();
                        double *wt = weight ? weight + 3 * i : nullptr;
                        if (wt)
                            wt[0] = wt[1] = wt[2] = 0;
                        int candidate = candidates.empty() ? -2 : candidates[i];
                        if (candidate >= 0 && candidate < n && tris[candidate].hit(x, y, best, wt))
                            chosen = candidate;
                        else if (candidate != -1) {
                            for (int k = counts[tile]; k < counts[tile + 1]; k++) {
                                int id = ids[k];
                                const Triangle &a = tris[id];
                                if (x < a.l || y < a.t || x > a.r || y > a.b)
                                    continue;
                                if (a.hit(x, y, best, wt)) {
                                    chosen = id;
                                    if (!depth && !weight)
                                        break;
                                }
                            }
                        }
                        if (depth)
                            depth[i] = best;
                        if (face)
                            face[i] = chosen;
                    }
            }
        };
#ifdef __APPLE__
        dispatch_apply_f((h + 7) / 8, DISPATCH_APPLY_AUTO, &block,
                         [](void *f, size_t k) { (*static_cast<decltype(block) *>(f))(k); });
#else
        for (int row = 0; row < (h + 7) / 8; row++)
            block(row);
#endif
        time->elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    });
}
