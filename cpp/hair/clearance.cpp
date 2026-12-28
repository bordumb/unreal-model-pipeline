// Apply pose-specific skin lifts and trim unresolved intersections before export.
#include "clearance.hpp"
#include <algorithm>
#include <climits>
namespace hair {
namespace {
void validate(std::span<const V> points, int k) {
    require(k >= 2 && points.size() <= INT_MAX && points.size() % k == 0, "invalid strand extent");
    for (const V &point : points)
        for (double x : point)
            require(std::isfinite(x) && std::abs(x) < 1e10, "invalid strand coordinate");
}
using Slice = std::span<const V>;
Slice view(Slice p, Slice poses, size_t v) { return v ? poses.subspan((v - 1) * p.size(), p.size()) : p; }
void shorten(V *out, Slice line, int first) {
    int k = line.size();
    double inv = 1. / (k - 1), last = first - .6;
    for (int j = 1; j < k; j++) {
        double t = (j == k - 1 ? 1 : j * inv) * last;
        int a = std::min(int(t), k - 2);
        double f = t - a;
        out[j] = line[a] * (1 - f) + line[a + 1] * f;
    }
}
} // namespace

I Clearance::intersections(Slice points, int steps, Slice posed) const {
    validate(points, steps);
    require(!solids.empty() && posed.size() == (solids.size() - 1) * points.size(),
            "wrong number of solid poses");
    validate(posed, steps);
    I first(points.size() / steps, steps);
    each(
        first.size(),
        [&](int i) {
            for (size_t v = 0; v < solids.size() && first[i] > 0; v++) {
                auto p = view(points, posed, v).subspan(size_t(i) * steps, steps);
                first[i] = std::min(first[i], solids[v].first(p));
            }
        },
        64);
    return first;
}
I Clearance::repair(Points &points, int k, const Carry &carry, Counts *counts) const {
    validate(points, k);
    require(!solids.empty(), "missing solid rest pose");
    if (counts)
        counts->fill(0);
    I watch(points.size() / k);
    std::iota(watch.begin(), watch.end(), 0);
    B alive(watch.size(), 1);
    Points active;
    for (int turn = 0; turn < 6 && !watch.empty(); turn++) {
        // Do not re-pose between lifts. All corrections refer to the same
        // initial line, including its unmodified root and previous offsets.
        active.resize(watch.size() * k);
        each(
            watch.size(), [&](int i) { std::copy_n(points.data() + watch[i] * k, k, active.data() + i * k); },
            256);
        auto poses = carry(active);
        auto first = intersections(active, k, poses);
        if (counts)
            (*counts)[turn] = std::count_if(first.begin(), first.end(), [&](int i) { return i < k; });
        each(
            watch.size(),
            [&](int i) {
                if (first[i] >= k)
                    return;
                V *out = points.data() + watch[i] * k;
                if (turn < 2) {
                    for (size_t v = 0; v < solids.size(); v++) {
                        auto q = view(active, poses, v).subspan(i * k, k);
                        for (int j = 1; j < k; j++)
                            out[j] = out[j] + (solids[v].lift(q[j]) - q[j]);
                    }
                } else if (first[i] < 2)
                    alive[watch[i]] = 0;
                else
                    shorten(out, Slice(active).subspan(i * k, k), first[i]);
            },
            32);
        size_t total = 0;
        for (size_t i = 0; i < watch.size(); i++)
            if (first[i] < k && alive[watch[i]])
                watch[total++] = watch[i];
        watch.resize(total);
    }
    I kept;
    kept.reserve(alive.size());
    for (int i = 0; i < int(alive.size()); i++) {
        if (!alive[i])
            continue;
        if (kept.size() != i)
            std::copy_n(points.data() + i * k, k, points.data() + kept.size() * k);
        kept.push_back(i);
    }
    points.resize(kept.size() * k);
    return kept;
}
void Clearance::verify(const Bundles &still, const std::vector<Bundles> &moving) const {
    require(!solids.empty() && moving.size() == solids.size(), "missing export pose");
    for (size_t v = 0; v < solids.size(); v++) {
        // The stationary GLB is shared by all poses. Check its unshifted
        // centerlines in each pose, even below the motion threshold.
        for (auto bundle : {&still, &moving[v]})
            for (auto &b : *bundle) {
                validate(b.p, b.steps);
                require(b.width.size() == b.count(), "missing width during clearance");
                B bad(b.count());
                each(
                    bad.size(),
                    [&](int i) { bad[i] = fault(v, Slice(b.p).subspan(i * b.steps, b.steps), b.width[i]); },
                    64);
                for (int type : {1, 2, 3}) {
                    int count = std::count(bad.begin(), bad.end(), type);
                    if (count)
                        throw std::runtime_error(
                            std::to_string(count) + " intersecting strands in " +
                            (bundle == &still ? "still" : "moving") + " pose " + std::to_string(v) + " (" +
                            std::array<std::string, 4>{"", "centerline", "width", "inside"}[type] + ")");
                }
            }
    }
}
} // namespace hair
