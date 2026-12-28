// Measure skin visible between neighbouring locks. Keep linear RGB and the local fibre direction.
#include "partings.hpp"
#include "core/core.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>

namespace {
using RGB = std::array<double, 3>;
double mean(const RGB &v) { return (v[0] + v[1] + v[2]) / 3; }

double exposure(const RGB &centre, const RGB &flank, const float *skin) {
    RGB toward, change;
    for (int k = 0; k < 3; ++k) {
        toward[k] = skin[k] - flank[k];
        change[k] = centre[k] - flank[k];
    }
    const double value = mean(toward), light = mean(change), colour = mean(flank);
    double power = 0, projection = 0, signal = 0, pigment = 0;
    for (int k = 0; k < 3; ++k) {
        // Neutral reflections cancel along the zero-mean colour axis.
        double c = toward[k] - value, d = change[k] - light;
        power += c * c;
        projection += change[k] * c;
        signal += d * d;
        pigment += (flank[k] - colour) * c;
    }
    if (power <= .0025)
        return 0;
    double share = projection / power, expected = value * share;
    if (share <= .009 || light * expected <= 0 || std::abs(light) <= .45 * std::abs(expected) ||
        share * share * power <= .8 * signal || std::abs(pigment) >= std::sqrt(power) * (.002 + .23 * colour))
        return 0;
    return share;
}
} // namespace

extern "C" int ll_partings(int w, int h, double near, const double *rgb, const float *bare,
                           const double *grain, const unsigned char *valid, float *result) {
    return checked([&] {
        require(w > 0 && h > 0 && w <= INT_MAX / h / 3 && near > 0 && near <= std::min(w, h) && rgb && bare &&
                    grain && valid && result,
                "invalid parting measurements");
        for (int i = 0; i < w * h; ++i) {
            result[i] = 0;
            if (!valid[i])
                continue;
            const double a = grain[i * 2], b = grain[i * 2 + 1], confidence = std::hypot(a, b);
            if (!(confidence > .18 && std::isfinite(confidence)))
                continue;
            double angle = std::atan2(b, a) * .5, c = std::cos(angle), s = std::sin(angle);
            auto strip = [&](double offset, RGB &out) {
                auto sample = [&](double along) {
                    int x = i % w + int(std::nearbyint(near * (along * c - offset * s)));
                    int y = i / w + int(std::nearbyint(near * (along * s + offset * c)));
                    return (x >= 0 && x < w && y >= 0 && y < h && valid[y * w + x]) ? 3 * (y * w + x) : -1;
                };
                int mid = sample(0), first = sample(-.13), last = sample(.13);
                if (mid < 0 || first < 0 || last < 0)
                    return false;
                for (int k = 0; k < 3; ++k)
                    out[k] = .25 * (rgb[first + k] + rgb[last + k] + 2 * rgb[mid + k]);
                return true;
            };
            RGB centre, flank;
            if (!strip(0, centre))
                continue;
            auto side = [&](double d) {
                return strip(d, flank) ? exposure(centre, flank, bare + 3 * i) : 0.;
            };
            double gap = 0;
            for (double d : {.24, .54, .85}) {
                const double left = side(-d);
                if (left > gap)
                    gap = std::max(gap, std::min(left, side(d)));
            }
            result[i] = float(std::min(gap, .14) * std::clamp((confidence - .18) / .22, 0., 1.));
        }
    });
}
