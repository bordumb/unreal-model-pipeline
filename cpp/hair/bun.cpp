// Form one swept twist from the tied root to a recessed tip in the measured knot.
#include "bun.hpp"
#include <cstdlib>
#include <string_view>

namespace hair {
bool twisted_bun() {
    auto mode = std::getenv("LIKENESS_BUN");
    return mode && std::string_view(mode) == "twist";
}

namespace {
// Estimate the silhouette from the dense coat. A high quantile rejects
// stray tips. Use the same 72 angular sectors as the contour fit.
using Rim = std::array<double, 72>;

double sector(const Knot &k, V r) {
    double angle = std::atan2(dot(k.plane[1], r), dot(k.plane[0], r));
    return 72 * (angle / (2 * pi) + 1.);
}
// A long wrap has more projected fibre per sample than the short control
// arcs. Measure the same amount of outer fibre in each profile.
double footprint(const Knot &k, const Bundle &b) {
    double sum = 0;
    for (int i = 0; i < b.count(); i++)
        for (int j = 1; j < b.steps; j++) {
            auto index = i * b.steps + j;
            V delta = b.p[index] - b.p[index - 1];
            sum += b.width[i] * std::hypot(dot(delta, k.plane[0]), dot(delta, k.plane[1]));
        }
    return sum;
}
Rim profile(const Knot &k, const Bundle &b, double fraction) {
    std::array<D, 72> lengths;
    for (auto p : b.p) {
        V r = p - k.mid;
        double projected = std::hypot(dot(k.plane[0], r), dot(k.plane[1], r));
        lengths[int(sector(k, r)) % 72].push_back(projected);
    }
    Rim radii{};
    for (int i = 0; i < 72; i++)
        if (!lengths[i].empty())
            radii[i] = percentile(lengths[i], 1. - fraction);
    return radii;
}
void preserve(const Knot &k, const Rim &before, double fringe, Bundle &over, Bundle &core, Bundle &away) {
    double area = footprint(k, over);
    Rim now = profile(k, over, area > 0 ? std::clamp(fringe / area, .001, .05) : .02), ratio{}, factor{};
    for (int i = 0; i < 72; i++)
        ratio[i] = before[i] > 0 && now[i] > 0 ? std::clamp(before[i] / now[i], .93, 1.07) : 1.;
    for (int i = 0; i < 72; i++)
        factor[i] = (ratio[(i + 71) % 72] + 2 * ratio[i] + ratio[(i + 1) % 72]) * .25;
    for (Bundle *b : {&over, &core, &away})
        each(
            b->p.size(),
            [&](int j) {
                auto &p = b->p[j];
                V r = p - k.mid;
                double angle = sector(k, r) - .5;
                int i = int(angle) % 72;
                double scale = std::lerp(factor[i], factor[(i + 1) % 72], angle - int(angle));
                double in_plane =
                    std::hypot(dot(k.plane[0], r), dot(k.plane[1], r)) / std::max(1.e-9, length(r));
                p = k.mid + r * (1. + step(in_plane, .62, .98) * (scale - 1.));
            },
            512);
}
} // namespace

void refine_bun(Bundle &over, Bundle &core, Bundle &away, const Knot &knot) {
    // Tilt the visible axis off the anatomical midline. The fitted ellipsoid and
    // its angular contour correction remain in the camera's original basis.
    V out = unit(knot.axis * .35 + V{.21, -.8, -.23});
    V right = unit(cross({0, 0, 1}, out));
    V up = cross(out, right);
    Rim before{};
    double fringe = 0;
    if (!knot.plane.empty()) {
        before = profile(knot, over, .02);
        fringe = .02 * footprint(knot, over);
    }
    auto wrap = [&](Bundle &b, double size, bool fly) {
        each(
            b.count(),
            [&](int i) {
                // Low-discrepancy offsets keep adjacent strands from forming rigid
                // sheets and keep the original root/colour generator untouched.
                double phase = 2 * pi * std::fmod((i + .5) * .6180339887498949, 1.);
                double ripple = 2 * pi * std::fmod((i + .5) * .414213562373095, 1.);
                double lift = std::cos(ripple);
                auto path = b.p.data() + i * b.steps;
                for (int j = 0; j < b.steps; j++) {
                    double t = double(j) / (b.steps - 1);
                    // Short loose wisps have fewer control points. Keep their
                    // arc short enough to avoid angular bends at the silhouette.
                    double along = fly ? .15 + .34 * t + .28 * (1 + lift) * .5 : t;
                    double span = along + .021 * std::sin(ripple + 6 * along);
                    // Open the gathered base in irregular locks. After crossing
                    // the dimple, turn the tips back underneath the opposite lock.
                    double base = (1 - step(span, .12, .34)) * (.066 + .039 * std::sin(5 * phase));
                    double tuck = step(span, .83, 1);
                    double phi = 2.43 - 2.45 * span + .19 * std::sin(phase + .73 * span) + base -
                                 (.345 + .07 * lift) * tuck * tuck * tuck;
                    double theta = phase + 6.35 * span + .20 * std::sin(phase + 2 * span) -
                                   .09 * std::sin(2 * phase - 1.5 * span);
                    V ring = right * std::cos(theta) + up * std::sin(theta);
                    V d = ring * std::sin(phi) + out * std::cos(phi);
                    double shift = step(span, .58, 1);
                    d = unit(d + right * (shift * .115 * std::sin(phase + 1)) +
                             up * (shift * .108 * std::cos(phase)));
                    V r = d * knot.wide + knot.axis * (dot(d, knot.axis) * (knot.high - knot.wide));
                    double curl = phase + .65 * t + .1 * std::sin(4 * phase);
                    double seam =
                        std::exp(-6 * (1 - std::cos(curl))) + .48 * std::exp(-8 * (1 - std::cos(curl - 2.6)));
                    double grain = .011 * std::sin(4 * curl + std::sin(7 * curl)) +
                                   .005 * std::cos(10 * curl + 1.5 * std::sin(3 * curl + 2 * t)) +
                                   .004 * std::sin(31 * phase + 2 * t);
                    double body = .964 - .142 * seam + grain + .024 * lift + .015 * std::sin(ripple + 10 * t);
                    if (fly)
                        body += .045 + .035 * std::sin(ripple + 6 * t) - .30 * std::pow(2 * t - 1, 4);
                    double gather = step(span, 0, .20 + .018 * std::sin(3 * phase));
                    double radius = size * (.56 + (body - .56) * gather - .394 * tuck);
                    path[j] = knot.mid + r * (radius * knot.swollen(r));
                }
            },
            128);
    };
    wrap(over, 1., false);
    wrap(core, .8, false);
    wrap(away, 1., true);
    if (!knot.plane.empty())
        preserve(knot, before, fringe, over, core, away);
}
} // namespace hair
