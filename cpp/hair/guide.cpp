// Combine photo grain and growth direction in a smooth field of scalp tangents.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "comb.hpp"

namespace hair {
namespace {
using Matrix = std::array<double, 9>;
using Nearby = std::array<int, 16>;
struct Link {
    double cost;
    int a, b;
};
struct Forest {
    I parent, size, sign;
    explicit Forest(int n) : parent(n), size(n, 1), sign(n, 1) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int i) {
        if (parent[i] == i)
            return i;
        int p = parent[i];
        parent[i] = find(p);
        sign[i] *= sign[p];
        return parent[i];
    }
    void join(int a, int b, int same) {
        int i = find(a), j = find(b);
        if (i == j)
            return;
        if (size[i] < size[j])
            std::swap(i, j);
        parent[j] = i;
        size[i] += size[j];
        sign[j] = same * sign[a] * sign[b];
    }
};

// Kruskal's minimum spanning forest also carries the relative signs. Its
// components vote independently, so strokes on opposite sides of a parting
// never force each other's direction.
void orient(const Ground &g, Points &flow, const Points &plan, const D &sure,
            const std::vector<Nearby> &near) {
    int n = flow.size();
    std::vector<Link> links;
    links.reserve(8 * n);
    for (int i = 0; i < n; i++)
        for (int k = 1; k < 9; k++) {
            int j = near[i][k];
            double align = std::abs(dot(flow[i], flow[j]));
            if (align > .8)
                links.push_back({1.001 - align, i, j});
        }
    std::sort(links.begin(), links.end(),
              [](Link a, Link b) { return std::tie(a.cost, a.a, a.b) < std::tie(b.cost, b.a, b.b); });
    Forest f(n);
    for (auto link : links)
        f.join(link.a, link.b, dot(flow[link.a], flow[link.b]) > 0 ? 1 : -1);
    D votes(n), weight(n);
    each(
        n,
        [&](int i) {
            V weighted{}, mean{};
            double sum = 0;
            for (int j : g.tree.query<40>(g.p[i]).ids) {
                sum += g.cover[j];
                weighted = weighted + g.p[j] * g.cover[j];
                mean = mean + g.p[j];
            }
            auto away = lay(weighted / std::max(sum, 1e-6) - mean / 40. + V{1e-9, 1e-9, 1e-9}, g.n[i]);
            double rim = g.cover[i] > .2 ? std::exp(-g.edge[i] / .7) : 0;
            weight[i] = std::clamp(sure[i], .02, 1.) * (dot(flow[i], plan[i]) + 4 * rim * dot(flow[i], away));
        },
        128);
    I first(n);
    for (int i = 0; i < n; i++) {
        int j = f.find(i);
        if (!first[j])
            first[j] = f.sign[i];
        votes[j] += f.sign[i] * weight[i];
    }
    for (int i = 0; i < n; i++) {
        int j = f.parent[i];
        flow[i] = flow[i] * (f.sign[i] * (votes[j] == 0 ? first[j] : (votes[j] > 0 ? 1 : -1)));
    }
}
void add(Matrix &m, V p, double weight) {
    for (int j = 0; j < 3; j++)
        for (int k = 0; k <= j; k++)
            m[3 * k + j] += weight * p[j] * p[k];
}
} // namespace

void Comb::guide() {
    auto start = Clock::now();
    int n = g.p.size();
    Points plan(n);
    flow.resize(n);
    D sure(n);
    std::vector<Matrix> m(n), next(n);
    std::vector<Nearby> near(n);
    each(
        n,
        [&](int i) {
            if (g.knot)
                plan[i] = lay(g.knot->mid - g.knot->axis * g.knot->high * .9 - g.p[i], g.n[i]);
            else {
                double down = step(g.n[i][2], .75, .25);
                plan[i] =
                    lay(lay(g.p[i] - V{1, -8.5, 190}, g.n[i]) * (1 - down) + lay({0, .25, -1}, g.n[i]) * down,
                        g.n[i]);
            }
            near[i] = g.tree.query<16>(g.p[i]).ids;
        },
        128);
    for (int v = 0; v < int(g.views.size()); v++) {
        const auto &view = g.views[v];
        auto apply = [&](const auto &held, bool mirrored) {
            each(
                n,
                [&](int i) {
                    V p = held.first[i], normal = held.second[i], top = p + normal * g.coat[i];
                    auto [line, clear] = view.along(top, normal, mirrored ? flip(plan[i]) : plan[i]);
                    V projected = lay(mirrored ? flip(line) : line, g.n[i]);
                    double w = std::pow(view.sees(p, normal), 1.5) * (mirrored ? .25 : 1.) *
                               std::clamp((clear - .35) / .4, 0., 1.) *
                               std::clamp(view.read(view.cover, view.at(top)) / .3, 0., 1.);
                    add(m[i], projected, w);
                    sure[i] += w;
                },
                256);
        };
        apply(g.held[v], false);
        if (view.name == "side")
            apply(g.twin(v), true);
    }
    for (int i = 0; i < n; i++)
        add(m[i], plan[i], .003);
    event(ctx, "hair.grain", start);
    start = Clock::now();
    for (int round = 0; round < 12; round++) {
        each(
            n,
            [&](int i) {
                Matrix sum{};
                for (int j : near[i])
                    for (int k = 0; k < 9; k++)
                        sum[k] += m[j][k];
                for (int k = 0; k < 9; k++)
                    next[i][k] = .5 * m[i][k] + sum[k] / 32.;
            },
            512);
        m.swap(next);
    }
    I status(n);
    each(
        n,
        [&](int i) {
            int size = 3, len = 96;
            double eigen[3], work[96];
            dsyev_("V", "L", &size, m[i].data(), &size, eigen, work, &len, &status[i]);
            flow[i] = lay({m[i][6], m[i][7], m[i][8]}, g.n[i]);
        },
        128);
    require(std::all_of(status.begin(), status.end(), [](int v) { return !v; }),
            "scalp grain eigensolver failed");
    event(ctx, "hair.tangents", start);
    start = Clock::now();
    orient(g, flow, plan, sure, near);
    for (int round = 0; round < 3; round++) {
        Points smooth(n);
        each(
            n,
            [&](int i) {
                V sum{};
                for (int j : near[i])
                    if (dot(flow[j], flow[i]) > 0)
                        sum = sum + flow[j];
                smooth[i] = lay(sum / 16. + flow[i] * 1e-9, g.n[i]);
            },
            256);
        flow.swap(smooth);
    }
    event(ctx, "hair.parting", start);
}

I Comb::roots() {
    D weights(g.p.size());
    double sum = 0;
    for (size_t i = 0; i < weights.size(); i++) {
        weights[i] = g.cover[i] > SOME ? 1 + 3 * std::exp(-g.edge[i]) : 0;
        sum += weights[i];
    }
    require(sum > 0, "no scalp coverage for hair");
    for (double &x : weights)
        x /= sum;
    return g.chance.sample(weights, g.knot ? 50000 : 60000);
}
} // namespace hair
