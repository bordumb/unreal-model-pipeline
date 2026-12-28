// Gather skin and ear triangles in rest and observed poses and fit exterior tangents.
#include "comb_audit.hpp"
#include "hair/comb.hpp"
#include <cstdio>
#include "hair/contact.hpp"
#include "packed_clearance.hpp"
namespace hair {
namespace {
// Keep all non-root-bearing surfaces solid. Labels are fitted once using
// rest geometry, then attached to the corresponding faces of every pose.
B supported(const Mesh &m, const Ground &g, const D &rest) {
    B labels(m.kinds.size());
    each(labels.size(), [&](int i) {
        if (m.kinds[i] != 0)
            return;
        const auto *f = m.faces.data() + 3 * i;
        auto uv = m.uv.data() + 6 * i;
        if (ear_patch(uv))
            return;
        auto mid = (at(m.mean, f[0]) + at(m.mean, f[1]) + at(m.mean, f[2])) / 3;
        double x = std::abs(mid[0]), y = mid[1], z = mid[2];
        float u = (uv[0] + uv[2] + uv[4]) / 3.f, v = (uv[1] + uv[3] + uv[5]) / 3.f;
        if (z <= 158 || y >= 13 || (std::min(u, 1 - u) < .12f && v < .16f && z < 182))
            return;
        auto oval = [&](double cx, double cz, double w, double h) {
            return square((x - cx) / w) + square((z - cz) / h) < 1;
        };
        if (y > 4 && (oval(3.3, 181.6, 3.4, 1.2) || oval(3.3, 179.4, 2.7, 1.5) || oval(0, 171.2, 3.4, 1.6) ||
                      oval(.9, 174.2, 1.3, .9)))
            return;
        auto a = at(rest, f[0]), b = at(rest, f[1]), c = at(rest, f[2]), center = (a + b + c) / 3;
        double r = std::max({length(a - center), length(b - center), length(c - center)});
        contact::Face face{a, b, c, {}, {}, false, false};
        I ids;
        g.tree.within(center, r + SPREAD, ids);
        for (int id : ids) {
            if (g.cover[id] <= SOME)
                continue;
            V p = g.p[id];
            if (length(contact::nearest(p, face) - p) <= SPREAD) {
                labels[i] = 1;
                break;
            }
        }
    });
    return labels;
}

} // namespace
void Comb::protect(const Stand &stand) {
    auto start = Clock::now();
    Mesh mesh = match::heads("models/heads", true);
    B ears(mesh.kinds.size());
    for (size_t i = 0; i < ears.size(); i++)
        if (mesh.kinds[i] == 0)
            ears[i] = ear_patch(mesh.uv.data() + 6 * i);
    auto rest = stand.person(ctx.home, "", mesh);
    auto scalp = supported(mesh, g, rest);
    std::printf("solid supported scalp faces %d\n", int(std::count(scalp.begin(), scalp.end(), 1)));
    Audit::capture("scalp-labels.bin", scalp.data(), scalp.size());
    auto &solids = clearance.emplace().solids;
    solids.push_back(scene(mesh, rest, ears, scalp, stand, clearance->packed));
    for (const auto &v : g.views) {
        require(v.points.size() == rest.size(), "different rest and posed counts");
        solids.push_back(scene(mesh, v.points, ears, scalp, stand, clearance->packed));
    }
    event(ctx, "hair.solid.build", start);
    start = Clock::now();
    each(
        flow.size(), [&](int i) { flow[i] = solids[0].past(g.p[i], g.n[i], flow[i]); }, 128);
    event(ctx, "hair.solid.flow", start);
}
void Comb::outside(Bundles &bundles) const {
    int id = 0;
    for (auto &b : bundles) {
        auto start = Clock::now();
        auto initial = b.count();
        Clearance::Counts counts;
        auto kept = clearance->repair(
            b.p, b.steps, [&](auto p) { return carry(p); }, &counts);
        require(b.tint.size() == initial && b.width.size() == initial, "inconsistent hair attributes");
        require(b.roughness.empty() || b.roughness.size() == initial, "inconsistent hair roughness");
        for (int i = 0; i < int(kept.size()); i++) {
            b.tint[i] = b.tint[kept[i]];
            b.width[i] = b.width[kept[i]];
            if (!b.roughness.empty())
                b.roughness[i] = b.roughness[kept[i]];
        }
        b.tint.resize(kept.size());
        b.width.resize(kept.size());
        if (!b.roughness.empty())
            b.roughness.resize(kept.size());
        std::printf("solid bundle %d kept %d of %d hairs, contacts", id, b.count(), initial);
        for (int n : counts)
            std::printf(" %d", n);
        std::printf("\n");
        std::fflush(stdout);
        event(ctx, "hair.solid.repair." + std::to_string(id), start);
        start = Clock::now();
        clearance->exterior(
            b, [&](auto p) { return carry(p); }, id);
        event(ctx, "hair.solid.volume." + std::to_string(id++), start);
    }
}
} // namespace hair
