// Gather strands into locks, wind a tied bun and grow stray hairs.
#include "comb.hpp"

namespace hair {
I gather(Bundle &b, Random &chance, double hold, std::span<const double> cling) {
    require(cling.empty() || cling.size() == b.count(), "invalid lock weights");
    int n = b.count(), k = b.steps;
    auto lead = chance.choice(n, std::max(20, n / 24));
    Points mid;
    mid.reserve(lead.size());
    for (int r : lead)
        mid.push_back(b.p[r * k + k / 2]);
    Tree tree(mid);
    D draw = chance.uniform(lead.size()), pull(k);
    for (int j = 0; j < k; j++)
        pull[j] = std::sin(pi * std::min(j * (1. / (k - 1)), .75) / 1.5);
    I locks(n);
    // Keep an immutable set of leaders so parallel interpolation reads only
    // original positions even when two leaders share a midpoint.
    Points shape;
    shape.reserve(k * lead.size());
    for (int r : lead)
        shape.insert(shape.end(), b.p.begin() + r * k, b.p.begin() + (r + 1) * k);
    each(
        n,
        [&](int i) {
            auto p = b.p.data() + i * k;
            int id = tree.query<1>(p[k / 2]).ids[0];
            locks[i] = id;
            double tug = (cling.empty() ? hold : hold * cling[i]) * (.4 + 1.2 * draw[id]);
            for (int j = 0; j < k; j++) {
                V delta = shape[id * k + j] - p[j];
                if (length(delta) < 3 * .35)
                    p[j] = p[j] + delta * std::clamp(tug * pull[j], 0., .9);
            }
        },
        128);
    return locks;
}

Bundle loose(const Ground &g, const Bundle &b, Random &chance, int count) {
    I root(count), index(count);
    for (int &i : root)
        i = chance.integer(0, b.count());
    for (int &j : index)
        j = chance.integer(1, std::max(2, int(b.steps * .6)));
    auto u = chance.uniform(count, .05, .75), s = chance.normal(count), a = chance.uniform(count, 0, .5),
         down = chance.uniform(count, .1, .7), tweak = chance.normal(count);
    Bundle fly(12, count);
    for (int i = 0; i < count; i++) {
        auto at = b.p.data() + root[i] * b.steps + index[i];
        V along = unit(at[1] - at[-1]), up = g.n[g.tree.query<1>(*at).ids[0]], side = cross(up, along);
        V go = along + up * u[i] + side * s[i] * .35,
          bend = along * a[i] - up * down[i] + side * tweak[i] * .45;
        double size = std::clamp(chance.gamma(.7), .3, 4.);
        for (int j = 0; j < 12; j++) {
            double t = j * (1. / 11);
            fly.p[i * 12 + j] = *at + (go * t + bend * (t * t)) * size;
        }
    }
    return fly;
}

std::pair<Bundle, I> wound(const Knot &knot, Random &chance, int count, double deep, int steps, double lean,
                           bool smooth_ridge) {
    auto up = chance.uniform(count, -1.45, 1.45), start = chance.uniform(count, 0, 2 * pi),
         arc = chance.uniform(count, 1.2, 3.2), wave = chance.normal(count), buried = chance.normal(count);
    V axis = knot.axis, e1 = unit(cross(axis, {1, 0, 0})), e2 = cross(axis, e1);
    require(length(e1) > .99, "degenerate knot axis");
    axis = axis * knot.high;
    e1 = e1 * knot.wide;
    e2 = e2 * knot.wide;
    double c = std::cos(lean), s = std::sin(lean);
    Bundle coils(steps, count);
    I locks(count);
    each(
        count,
        [&](int i) {
            double y = std::sin(up[i]), low = 1 - deep * std::abs(buried[i]);
            for (int j = 0; j < steps; j++) {
                double t = j == steps - 1 ? 1 : j * (1. / (steps - 1));
                double turn = start[i] + arc[i] * t;
                double h = std::clamp(y * .97 + .13 * std::sin(turn + 2.2 * y) +
                                          wave[i] * .05 * std::sin(turn * 1.7),
                                      -.985, .985);
                if (j == steps / 2)
                    locks[i] = int((h + 1) * 12);
                double ridge = (smooth_ridge ? .99 : .98) +
                               (smooth_ridge ? .015 : .03) * std::cos((h + 1) / 2 * 4 * 2 * pi - pi);
                double r = std::sqrt(1 - h * h) * ridge * low, x = h * low, yaw = r * std::cos(turn);
                V pos = axis * (x * c - yaw * s) + e1 * (x * s + yaw * c) + e2 * (r * std::sin(turn));
                coils.p[i * steps + j] = knot.mid + pos * knot.swollen(pos);
            }
        },
        64);
    return {std::move(coils), std::move(locks)};
}
} // namespace hair
