// Draw each bundle's geometry and colour attributes in reference RNG order.
#include "comb.hpp"
#include "coils.hpp"

namespace hair {
namespace {
void tint(Bundle &b, Random &chance, const I &locks, V tone) {
    require(!locks.empty() && locks.size() == b.tint.size(), "invalid lock count");
    auto shades = chance.normal(1 + *std::max_element(locks.begin(), locks.end()));
    for (int i = 0; i < b.count(); i++)
        b.tint[i] = tone * std::exp(.25 * shades[locks[i]] + .35 * chance.normal());
}
void width(Bundle &b, Random &chance, double factor = 1) {
    auto widths = chance.uniform(b.count(), .75, 1.2);
    for (int i = 0; i < b.count(); i++)
        b.width[i] = factor * (WIDE * widths[i]);
}
void plain(Bundle &b, double width, V colour) {
    b.width.assign(b.count(), width);
    b.tint.assign(b.count(), colour);
}

} // namespace

Bundles Coils::grow(const Comb &comb) const {
    auto start = Clock::now();
    const auto &g = comb.g;
    int n = roots.size();
    Random rng(89);
    Points scatter = rng.normals(n);
    D offset = rng.uniform(n, 0, .115);
    std::vector<Site> sites(n);
    each(n, [&](int i) {
        int r = roots[i];
        auto [foot, normal, index] = g.near(g.p[r] + lay(scatter[i], g.n[r]) * offset[i]);
        sites[i] = {foot, normal, comb.flow[r], g.edge[r], g.coat[r]};
    }, 128);
    auto top = springs(sites, g.tone, rng);
    auto held = comb.carry(top.p);
    B keep(n, 1);
    // Reject the entire path before sampling backing fibres. Hidden arcs
    // should not disappear just because the skin in front of them is bare.
    for (size_t v = 0; v < g.views.size(); ++v) {
        const auto &view = g.views[v];
        each(n, [&](int i) {
            auto line = held.data() + v * top.p.size() + i * top.steps;
            for (int mirror = 0; mirror <= (view.name == "side"); ++mirror)
                for (int j = 0; keep[i] && j < top.steps; ++j) {
                    V q = view.at(mirror ? flip(line[j]) : line[j]);
                    if (view.read(view.empty, q) > .13 && q[2] < view.read(view.far, q, 1e5) + .1)
                        keep[i] = 0;
                }
        }, 128);
    }
    auto result = layers(top, sites, keep, g.tone);
    event(comb.ctx, "hair.coils.grow", start);
    return result;
}

Bundles Comb::grown(const I &root, int turn) const {
    auto start = Clock::now();
    Random chance(11);
    auto [top, locks] = hairs(root, chance);
    I thick;
    for (int i = 0; i < int(g.p.size()); i++)
        if (g.cover[i] > .97 && g.edge[i] > .8)
            thick.push_back(i);
    auto lower = chance.choice(thick.size(), std::min<int>(5000, thick.size()));
    for (auto &i : lower)
        i = thick[i];
    auto [under, stop] = follow(lower, chance, true);
    if (g.knot)
        cut(under, stop);
    auto fly = loose(g, top, chance, 260);
    width(top, chance);
    for (int i = 0; i < top.count(); i++)
        top.width[i] *= fine(root[i]);
    tint(top, chance, locks, g.tone);
    plain(under, .05, g.tone * .7);
    width(fly, chance, .7);
    fly.tint.assign(fly.count(), g.tone);
    Bundles result;
    result.push_back(std::move(top));
    result.push_back(std::move(under));
    result.push_back(std::move(fly));
    event(ctx, "hair.layers", start);
    if constexpr (LL_PHOTO_HAIRLINE) {
        Random thinning(23);
        feather(result[0], thinning, 0, turn);
        feather(result[1], thinning, 1, turn);
        if (g.photo_hairline)
            result[2].join(temples(result[2].steps));
    }
    if (g.knot) {
        start = Clock::now();
        auto &knot = *g.knot;
        auto [coils, inner] = wound(knot, chance, 8500, .05, 26, 0., g.photo_hairline);
        auto [over, outer] = wound(knot, chance, 4500, .05, 26, .75, g.photo_hairline);
        over.join(coils);
        outer.insert(outer.end(), inner.begin(), inner.end());
        auto core = wound(knot, chance, 1500, 0, 20, 0., g.photo_hairline).first;
        core.join(wound(knot, chance, 1500, 0, 20, 1.57, g.photo_hairline).first);
        auto away = LL_PHOTO_HAIRLINE ? escaping(knot, chance, 320) : wound(knot, chance, 160, 0, 12).first;
        if (!g.photo_hairline)
            for (int i = 0; i < away.count(); i++) {
                double amount = chance.gamma(.3);
                for (int j = 0; j < 12; j++) {
                    V &p = away.p[i * 12 + j];
                    p = p + unit(p - knot.mid) * (std::pow(j * (1. / 11), 1.5) * amount);
                }
            }
        for (auto &p : core.p)
            p = knot.mid + (p - knot.mid) * .93;
        width(over, chance);
        tint(over, chance, outer, g.tone);
        plain(core, .22, g.tone * .7);
        width(away, chance, g.photo_hairline ? .85 : .7);
        away.tint.assign(away.count(), g.tone);
        result.push_back(std::move(over));
        result.push_back(std::move(core));
        result.push_back(std::move(away));
        event(ctx, "hair.coils", start);
    }
    return result;
}
} // namespace hair
