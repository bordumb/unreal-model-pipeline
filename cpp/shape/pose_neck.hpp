#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace pose_neck {
// The local contour warp can select opposite neighbours on touching vertices.
// Smooth only the displacement field in the interior of the posed profile.
// Keep constrained silhouettes, jaw, shoulders and the underlying rig intact.
inline void smooth(int count, const double *rig, double *posed, const double *xy, int edges,
                   const double *edge, double pixels_per_cm) {
    struct Site {
        int i;
        double shift[3], blend;
    };
    std::vector<Site> sites;
    auto taper = [](double q) {
        q = std::clamp(q, 0., 1.);
        return q * q * (3 - 2 * q);
    };
    // The solver works in the canonical centimetre frame of the 166 cm jaw cut.
    // Fade on both sides of the neck and blend across coincident mesh seams.
    for (int i = 0; i < count; ++i) {
        auto q = rig + 3 * i;
        if (std::abs(q[0]) > 11 || std::abs(q[1]) > 11 || q[2] < 150 || q[2] > 174)
            continue;
        double w = taper((171. - q[2]) / 2.) * taper((q[2] - 155.) / 4.) * taper((8. - std::abs(q[0])) / 2.) *
                   taper((7. - std::abs(q[1])) / 2.);
        // The last fitted outline is the constraint. Leave one cm unmodified
        // and taper over another 1.5 cm so the filter cannot introduce a ridge.
        if (w > 0) {
            double d2 = INFINITY;
            for (int j = 0; j < edges; ++j) {
                double x = xy[2 * i] - edge[2 * j], y = xy[2 * i + 1] - edge[2 * j + 1];
                d2 = std::min(d2, x * x + y * y);
            }
            w *= taper((std::sqrt(d2) / pixels_per_cm - 1.) / 1.5);
        }
        Site a{i, {}, w};
        for (int j = 0; j < 3; ++j)
            a.shift[j] = posed[3 * i + j] - q[j];
        sites.push_back(a);
    }

    constexpr double radius = .80;
    for (auto &a : sites)
        if (a.blend > 0) {
            auto p = rig + a.i * 3;
            double sum[3] = {}, total = 0;
            for (auto &b : sites) {
                auto q = rig + b.i * 3;
                double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                double d = (dx * dx + dy * dy + dz * dz) / (radius * radius);
                if (d > 16)
                    continue;
                double weight = std::exp(-.5 * d);
                for (int j = 0; j < 3; ++j)
                    sum[j] += weight * b.shift[j];
                total += weight;
            }
            double length2 = 0;
            for (int j = 0; j < 3; ++j) {
                sum[j] = sum[j] / total - a.shift[j];
                length2 += sum[j] * sum[j];
            }
            double scale = .30 / std::max(.30, std::sqrt(length2));
            for (int j = 0; j < 3; ++j)
                posed[3 * a.i + j] += a.blend * scale * sum[j];
        }
}
} // namespace pose_neck
