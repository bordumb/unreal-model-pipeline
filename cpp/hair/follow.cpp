// Trace scalp tangents to the knot and stop strands at visible bare skin.
#include "comb.hpp"

extern "C" {
int ll_scalp(int, const double *, void **);
void ll_drop_scalp(void *);
int ll_carry(void *, int, int, int, const double *, const double *, const double *, double *);
}
namespace hair {
Comb::Comb(const StageContext &ctx) : ctx(ctx), g(ctx, LL_PHOTO_HAIRLINE, true) {
    auto start = Clock::now();
    int n = g.p.size();
    require(n >= 40 && g.views.size() == g.held.size() && !g.views.empty(), "invalid fitted scalp");
    guide();
    start = Clock::now();
    displacement.resize(g.views.size() * n);
    for (size_t v = 0; v < g.views.size(); v++)
        for (int i = 0; i < n; i++)
            displacement[n * v + i] = g.held[v].first[i] - g.p[i];
    event(ctx, "hair.displacement", start);
    check(ll_scalp(n, g.p.front().data(), &scalp));
}
Comb::~Comb() { ll_drop_scalp(scalp); }

Points Comb::carry(std::span<const V> points) const {
    auto start = Clock::now();
    D weight;
    if (g.knot) {
        weight.resize(points.size());
        each(points.size(), [&](int i) { weight[i] = step(g.knot->deep(points[i]), .9, 1.4); });
    }
    Points result(points.size() * g.views.size());
    if (!result.empty())
        check(ll_carry(scalp, g.p.size(), g.views.size(), points.size(), displacement.front().data(),
                       points.front().data(), weight.empty() ? nullptr : weight.data(),
                       result.front().data()));
    event(ctx, "hair.carry", start);
    return result;
}

double Comb::fine(int root) const { return .45 + .55 * step(g.edge[root], 0, 1); }
namespace {
V sample(const V *p, int n, double t) {
    int i = std::min(int(t), n - 2);
    double f = t - i;
    return p[i] * (1 - f) + p[i + 1] * f;
}

// A linear extension at each end keeps Gaussian smoothing from pulling the
// first segment out of the skin. Radius four is round(4 * sigma).
void smooth(V *p, int n) {
    static const auto kernel = [] {
        std::array<double, 5> w{};
        double sum = 0;
        for (int k = 0; k <= 4; k++) {
            w[k] = std::exp(-.5 / (.9 * .9) * k * k);
            sum += (k ? 2 : 1) * w[k];
        }
        for (auto &v : w)
            v /= sum;
        return w;
    }();
    V line[42];
    std::copy_n(p, n, line + 4);
    for (int i = 1; i <= 4; i++) {
        line[4 - i] = p[0] * 2 - p[i];
        line[n + 3 + i] = p[n - 1] * 2 - p[n - 1 - i];
    }
    for (int j = 0; j < n; j++)
        for (int axis = 0; axis < 3; axis++) {
            double s = line[j + 4][axis] * kernel[0];
            for (int k = 4; k >= 1; k--)
                s += (line[j + 4 - k][axis] + line[j + 4 + k][axis]) * kernel[k];
            p[j][axis] = s;
        }
}
} // namespace

void cut(Bundle &b, const D &stop) {
    int k = b.steps;
    each(
        b.count(),
        [&](int i) {
            V line[34];
            auto p = b.p.data() + i * k;
            std::copy_n(p, k, line);
            for (int j = 0; j < k; j++)
                p[j] = sample(line, k, j * (1. / (k - 1)) * std::max(stop[i], .3));
        },
        128);
}

std::pair<Bundle, D> Comb::follow(const I &root, Random &chance, bool layer) const {
    auto start = Clock::now();
    int n = root.size(), k = g.knot ? (layer ? 20 : 34) : (layer ? 6 : 10);
    Bundle b(k, n);
    D stop(n, k - 1), high(n, .45), distance(n, g.knot ? 30 : 2), veer(n);
    // Draw in array order, before parallel traversal, to keep PCG64 independent of scheduling.
    if (!layer) {
        if (g.knot) {
            for (auto &v : high)
                v = std::clamp(1 - std::abs(chance.normal()) * .22, .2, 1.02);
        } else {
            auto r = chance.uniform(n, .7, 1.15);
            for (int i = 0; i < n; i++)
                distance[i] = 3.2 * std::clamp(g.coat[root[i]] / 1.6, .25, 1.) * r[i];
            high = chance.uniform(n, .3, 1.1);
        }
        for (auto &v : veer)
            v = chance.normal() * (g.knot ? .03 : .2);
        // Extend coherent overlapping sweeps only behind the short rim.
        if (!sweep_strength.empty())
            for (int i = 0; i < n; ++i) {
                int r = root[i];
                double w = sweep_strength[r] * step(g.edge[r], .35, 1.45) * step(g.coat[r], .55, 1.45);
                distance[i] *= 1 + .95 * w;
                veer[i] *= 1 - .78 * w;
                high[i] += (.91 - high[i]) * (.58 * w);
            }
    }
    auto offset = chance.normals(n);
    auto radius = chance.uniform(n), rise = chance.uniform(n, .25, .95);
    D share(k, 0);
    for (int j = 1; j < k; j++)
        share[j] = .2 + (j - 1) * (.8 / (k - 2));
    share.back() = 1;
    auto sum = std::accumulate(share.begin(), share.end(), 0.);
    for (double &s : share)
        s /= sum;
    V base{};
    double best = INFINITY;
    if (g.knot)
        for (size_t i = 0; i < g.p.size(); i++) {
            auto q = g.p[i] + g.n[i] * g.coat[i] - g.knot->mid;
            if (dot(q, q) < best) {
                best = dot(q, q);
                base = g.p[i];
            }
        }
    each(
        n,
        [&](int r) {
            auto p = b.p.data() + r * k;
            int i = root[r];
            auto offset_dir = lay(offset[r], g.n[i]);
            auto scatter =
                rest.empty() ? offset_dir * radius[r] * .08 : offset_dir * std::sqrt(radius[r]) * SPREAD;
            auto [foot, nn, id] = g.near(g.p[i] + scatter);
            auto turn = [&](int index, V normal) {
                return flow[index] * std::cos(veer[r]) + cross(normal, flow[index]) * std::sin(veer[r]);
            };
            double gone = 0;
            bool leaving = false;
            for (int j = 0; j < k; j++) {
                if (j && g.knot)
                    leaving = leaving || length(foot - base) < 1.5 ||
                              g.knot->deep(p[j - 1]) < 1 + 1.5 / g.knot->wide;
                if (leaving) {
                    V go = g.knot->mid - p[j - 1], was = p[j - 1] - p[std::max(0, j - 2)];
                    double far = length(go);
                    go = unit(go, 1e-6) * .45 + unit(was, 1e-6);
                    p[j] = p[j - 1] + unit(go, 1e-6) * std::min(distance[r] * share[j], far);
                } else {
                    double up = j ? g.coat[id] * high[r] * (1 - std::exp(-2.5 * gone / rise[r])) : -.05;
                    p[j] = foot + nn * up;
                    if (j + 1 < k) {
                        double pace = distance[r] * share[j + 1];
                        auto [half, normal, h] = g.near(foot + turn(id, nn) * pace / 2);
                        std::tie(foot, nn, id) = g.near(foot + turn(h, normal) * pace);
                        gone += pace;
                    }
                }
                if (g.knot && stop[r] == k - 1 && g.knot->deep(p[j]) < .7)
                    stop[r] = j;
            }
            smooth(p, k);
        },
        64);
    event(ctx, layer ? "hair.undercoat" : "hair.follow", start);
    return {std::move(b), std::move(stop)};
}

std::pair<Bundle, I> Comb::hairs(const I &root, Random &chance) const {
    auto [b, stop] = follow(root, chance, false);
    auto start = Clock::now();
    int n = b.count(), k = b.steps;
    D into = chance.uniform(n, 0, 1.6);
    // Test fractional samples in increasing order. Earlier cuts cannot be
    // undone, so samples beyond the first skin or knot stop are unnecessary.
    constexpr int finer = 3;
    int count = (k - 1) * finer;
    I ends(n);
    each(
        n,
        [&](int r) {
            auto p = b.p.data() + k * r;
            for (int j = 1; j < stop[r]; j++) {
                auto nearest = g.tree.query<1>(p[j]);
                if (g.cover[nearest.ids[0]] < SOME && nearest.d[0] < 1) {
                    stop[r] = j;
                    break;
                }
            }
            ends[r] = std::max(0, int(stop[r]) * finer - finer);
        },
        128);
    I offsets(n + 1);
    std::partial_sum(ends.begin(), ends.end(), offsets.begin() + 1);
    Points q(offsets.back());
    each(
        n,
        [&](int r) {
            for (int j = 0; j < ends[r]; j++)
                q[offsets[r] + j] = sample(b.p.data() + k * r, k, (j + finer) * (1. / count) * (k - 1));
        },
        128);
    auto poses = carry(q);
    each(
        n,
        [&](int r) {
            for (size_t v = 0; v < g.views.size(); v++) {
                auto &view = g.views[v];
                for (int j = 0; j < ends[r] && j + finer < stop[r] * finer; j++) {
                    V p = poses[v * q.size() + offsets[r] + j];
                    auto bare = [&](V x) {
                        V at = view.at(x);
                        return view.read(view.empty, at) > .12 * into[r] &&
                               at[2] < view.read(view.far, at, 1e5) + .1;
                    };
                    if (bare(p) || (view.name == "side" && bare(flip(p)))) {
                        stop[r] = double(j + finer) / finer;
                        break;
                    }
                }
            }
        },
        64);
    cut(b, stop);
    event(ctx, "hair.trim", start);
    D cling;
    if (!rest.empty()) {
        cling.resize(n);
        for (int i = 0; i < n; i++)
            cling[i] = step(g.edge[root[i]], .3, 2.);
    }
    auto locks = gather(b, chance, g.knot ? .45 : .6, cling);
    return {std::move(b), std::move(locks)};
}
} // namespace hair
