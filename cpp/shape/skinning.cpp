// Apply weighted joint transforms to mesh vertices.
#include "core/core.h"
#include "pose_neck.hpp"
#include <cmath>
#include <array>
#include <algorithm>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace {
struct Screen {
    double x, y, z;
};

// Evaluate the same 5x5 chamfer metric at the observed silhouette points
// only. Diagonal and knight costs are rounded as 16.16 fixed point.
double distance(const unsigned char *mask, int w, int h, int x, int y) {
    int inside = mask[y * w + x];
    int best = std::max(w, h) * 2 * 65536;
    auto probe = [&](int dx, int dy) {
        int u = x + dx, v = y + dy;
        if (u < 0 || u >= w || v < 0 || v >= h || mask[v * w + u] == inside)
            return;
        int a = std::max(std::abs(dx), std::abs(dy)), b = std::min(std::abs(dx), std::abs(dy));
        int knights = std::min(b, a - b);
        int cost = knights * 143976 + (b - knights) * 91750 + (a - b - knights) * 65536;
        best = std::min(best, cost);
    };
    for (int r = 1; r <= std::max(w, h) && r * 65536 < best; ++r) {
        for (int i = -r; i <= r; ++i) {
            probe(i, r);
            probe(i, -r);
            if (i > -r && i < r) {
                probe(r, i);
                probe(-r, i);
            }
        }
    }
    return (inside ? best : -best) / 65536. - .5;
}

void draw(const Screen &a, const Screen &b, const Screen &c, int w, int h, unsigned char *mask) {
    if (std::min({a.z, b.z, c.z}) <= 1)
        return;
    double dx = b.x - a.x, dy = b.y - a.y, ex = c.x - a.x, ey = c.y - a.y, area = dx * ey - dy * ex;
    if (std::abs(area) < 1e-9)
        return;
    int lo = int(std::clamp(std::floor(std::min({a.x, b.x, c.x})), 0., double(w)));
    int hi = int(std::clamp(std::ceil(std::max({a.x, b.x, c.x})), -1., double(w - 1)));
    int bottom = int(std::clamp(std::floor(std::min({a.y, b.y, c.y})), 0., double(h)));
    int top = int(std::clamp(std::ceil(std::max({a.y, b.y, c.y})), -1., double(h - 1)));
    for (int y = bottom; y <= top; ++y)
        for (int x = lo; x <= hi; ++x) {
            if (mask[y * w + x])
                continue;
            double u = ((x - a.x) * ey - (y - a.y) * ex) / area;
            double v = (dx * (y - a.y) - dy * (x - a.x)) / area;
            if (u >= -1e-6 && v >= -1e-6 && u + v <= 1 + 1e-6)
                mask[y * w + x] = 1;
        }
}
} // namespace

extern "C" int ll_pose_neck(int n, const double *rig, double *posed, const double *xy,
                            int edges, const double *edge, double px) {
    return checked([&] {
        require(n > 0 && n <= INT32_MAX / 3 && edges > 0 && edges <= INT32_MAX / 2 && rig && posed &&
                    xy && edge && rig != posed && std::isfinite(px) && px > 0,
                "bad profile warp input");
        pose_neck::smooth(n, rig, posed, xy, edges, edge, px);
    });
}

// Each vertex has a constant weighted position and weight per moving joint.
// Seam corrections are already linear combinations of these coefficients.
// The camera and skeleton are composed once per trial outside the vertex loop.
extern "C" int ll_pose(int n, int faces, int trials, int count, int cols, int w, int h, const double *basis,
                       const double *matrices, const int *tri, const int *queries, double zoom, double cx,
                       double cy, double *out) {
    return checked([&] {
        require(n > 0 && faces > 0 && trials > 0 && trials <= 128 && count > 0 && cols > 0 && cols <= 256 &&
                    w > 0 && h > 0 && w <= 8192 && h <= 8192 && faces < INT32_MAX / 3 &&
                    int64_t(n) * cols < INT32_MAX && int64_t(count) * trials < INT32_MAX && zoom > 0 &&
                    std::isfinite(zoom) && std::isfinite(cx) && std::isfinite(cy) && basis && matrices &&
                    tri && queries && out,
                "bad pose input");
        for (int k = 0; k < 3 * faces; ++k)
            require(tri[k] >= 0 && tri[k] < n, "bad pose topology");
        for (int k = 0; k < count; k++)
            require(queries[2 * k] >= 0 && queries[2 * k] < w && queries[2 * k + 1] >= 0 &&
                        queries[2 * k + 1] < h,
                    "sample outside pose frame");
        for (int k = 0; k < trials * cols * 3; k++)
            require(std::isfinite(matrices[k]), "bad joint transform");
        // Allocate before dispatch so a failed allocation is handled by the caller.
        int workers = std::min(8, trials);
        std::vector<Screen> screen(size_t(workers) * n);
        std::vector<unsigned char> masks(size_t(workers) * w * h);
        auto worker = [&](int id) {
            auto p = screen.data() + size_t(id) * n;
            auto mask = masks.data() + size_t(id) * w * h;
            for (int batch = id; batch < trials; batch += workers) {
                auto m = matrices + batch * cols * 3;
                for (int i = 0; i < n; ++i) {
                    auto row = basis + i * cols;
                    double x = 0, y = 0, z = 0;
                    for (int k = 0; k < cols; ++k) {
                        x += row[k] * m[k * 3];
                        y += row[k] * m[k * 3 + 1];
                        z += row[k] * m[k * 3 + 2];
                    }
                    p[i] = z > 1 ? Screen{cx + zoom * x / z, cy + zoom * y / z, z} : Screen{0, 0, 0};
                }
                std::fill(mask, mask + w * h, 0);
                for (int j = 0; j < faces * 3; j += 3)
                    draw(p[tri[j]], p[tri[j + 1]], p[tri[j + 2]], w, h, mask);
                for (int k = 0; k < count; ++k)
                    out[batch * count + k] = distance(mask, w, h, queries[2 * k], queries[2 * k + 1]);
            }
        };
#ifdef __APPLE__
        dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &worker,
                         [](void *f, size_t i) { (*static_cast<decltype(worker) *>(f))(int(i)); });
#else
        for (int k = 0; k < workers; ++k)
            worker(k);
#endif
    });
}
