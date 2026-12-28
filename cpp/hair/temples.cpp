// Extend the photographic fringe at supported temples and lift the loose tips off the bun.
#include "comb.hpp"
namespace hair {
Bundle Comb::temples(int k) const {
    auto start = Clock::now();
    Random chance(37);
    Bundle all(k);
    require(k >= 4 && k <= 34, "invalid temple sample count");
    if (g.views.size() == 2) {
        const auto &front = g.views[0], &side = g.views[1];
        require(front.name == "front" && side.name == "side", "expected front and side views");
        for (const auto &ear : g.ears) {
            require(!ear.empty(), "missing ear vertices");
            double low = INFINITY, high = -INFINITY, ahead = -INFINITY, center = 0;
            for (auto p : ear) {
                low = std::min(low, p[2]);
                high = std::max(high, p[2]);
                ahead = std::max(ahead, p[1]);
                center += p[0];
            }
            double h = high - low, sign = (center > 0) - (center < 0);
            require(h > 0 && h < 50, "invalid ear height");
            I pool;
            for (size_t i = 0; i < g.p.size(); ++i) {
                auto p = g.p[i];
                double forward = (p[1] - ahead) / h, up = (p[2] - high) / h;
                if (g.cover[i] > .9 && sign * g.n[i][0] > .7 && forward > -.05 && forward < .23 && up > -.1 &&
                    up < .18)
                    pool.push_back(i);
            }
            if (pool.empty())
                continue;
            int n = int(std::nearbyint(h / (3 * WIDE * .45)));
            I root(n);
            for (auto &r : root)
                r = pool[chance.integer(0, pool.size())];
            auto height = chance.uniform(n, .32, .72), lift = chance.uniform(n, .02, .18),
                 arc = chance.uniform(n, 1.8, 3.1), sweep = chance.normal(n), curl = chance.normal(n);
            auto normals = chance.normals(n);
            auto off = chance.uniform(n, 0, SPREAD), visibility = chance.uniform(n);
            Points line(n * k);
            for (int i = 0; i < n; i++) {
                auto p = g.p[root[i]] + lay(normals[i], g.n[root[i]]) * off[i];
                for (int j = 0; j < k; j++) {
                    double t = j == k - 1 ? 1 : j * (1. / (k - 1));
                    V drift{sign * lift[i] * std::sin(t * arc[i]),
                            (-.04 + .08 * sweep[i]) * t + .04 * curl[i] * std::sin(t * pi), -height[i] * t};
                    line[i * k + j] = p + drift * h;
                }
            }
            auto pose = carry(line);
            double flip = sign * ((side.cam.at[0] > 0) - (side.cam.at[0] < 0));
            D stop;
            Bundle kept(k);
            for (int i = 0; i < n; i++) {
                double threshold = std::sqrt(visibility[i]);
                int last = k - 1;
                for (int j = 0; j < k; j++) {
                    V a = pose[i * k + j], b = pose[line.size() + i * k + j];
                    b[0] *= flip;
                    if (std::min(front.read(front.cover, front.at(a)), side.read(side.cover, side.at(b))) <
                        threshold) {
                        last = j - 1;
                        break;
                    }
                }
                if (last < 3)
                    continue;
                stop.push_back(last);
                kept.p.insert(kept.p.end(), line.data() + i * k, line.data() + (i + 1) * k);
            }
            kept.width.resize(stop.size());
            kept.tint.resize(stop.size());
            cut(kept, stop);
            all.join(kept);
        }
    }
    for (auto &t : all.tint)
        t = g.tone * std::exp(.35 * chance.normal());
    for (auto &d : all.width)
        d = WIDE * .45 * (.75 + chance.unit() * (1.2 - .75));
    std::printf("temple strands %d\n", all.count());
    event(ctx, "hair.temples", start);
    return all;
}
Bundle escaping(const Knot &knot, Random &chance, int count) {
    auto b = wound(knot, chance, count, 0., 12, 0., true).first;
    D lengths(count);
    for (auto &s : lengths)
        s = std::min(std::max(.5, chance.gamma(.85)), std::min(4., knot.wide));
    D lift = chance.uniform(count, .1, .7), dip = chance.uniform(count, 0, .8), drift = chance.normal(count);
    for (int i = 0; i < count; i++) {
        auto p = b.p.data() + 12 * i;
        V root = p[0], along = unit(p[1] - root), outward = unit(root - knot.mid),
          aside = cross(along, outward);
        for (int j = 0; j < 12; j++) {
            double t = j * (1. / 11);
            p[j] =
                root - outward * .05 +
                (along * t + outward * (lift[i] * t - dip[i] * (t * t)) + aside * (.3 * drift[i] * (t * t))) *
                    lengths[i];
        }
    }
    return b;
}
} // namespace hair
