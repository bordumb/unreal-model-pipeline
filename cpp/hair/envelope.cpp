// Validate and project finite-radius fibers in the rest frame and all output poses.
#include "clearance.hpp"
#include <cstdio>
namespace hair {
namespace {
enum Action : unsigned char { pass, projected, inside, root_blocked, stalled, unresolved };
bool submerged(const Solid &solid, std::span<const V> path) {
    for (size_t j : {path.size() - 1, path.size() / 2, size_t(1)})
        if (solid.inside(path[j]))
            return true;
    return false;
}
} // namespace
int Clearance::fault(size_t pose, std::span<const V> path, double width) const {
    const auto &solid = solids[pose];
    if (solid.first(path) < path.size())
        return 1;
    if (solid.envelope(path, width))
        return 2;
    if (submerged(solid, path))
        return 3;
    return 0;
}
void Clearance::exterior(Bundle &bundle, const Carry &carry, int id) const {
    int k = bundle.steps, n = bundle.count();
    require(k >= 2 && bundle.width.size() == n && bundle.tint.size() == n &&
                (bundle.roughness.empty() || bundle.roughness.size() == n), "incomplete fiber attributes");
    for (double width : bundle.width)
        require(width > 0 && width < 10 && std::isfinite(width), "invalid fiber width");
    I watch(n);
    std::iota(watch.begin(), watch.end(), 0);
    B state(n);
    std::vector<int> histories;
    constexpr int iterations = 8;
    Points active;
    for (int turn = 0; turn <= iterations && !watch.empty(); turn++) {
        active.resize(watch.size() * k);
        for (int i = 0; i < int(watch.size()); i++)
            std::copy_n(bundle.p.data() + watch[i] * k, k, active.data() + i * k);
        auto poses = carry(active);
        require(poses.size() == (solids.size() - 1) * active.size(), "incomplete strand poses");
        for (auto &p : poses)
            for (auto v : p)
                require(std::isfinite(v), "invalid carried strand");
        B retry(watch.size());
        each(
            watch.size(),
            [&](int i) {
                int index = watch[i];
                auto width = bundle.width[index];
                Points delta(k);
                bool hit = false, root = false;
                for (size_t v = 0; v < solids.size(); v++) {
                    auto p = v ? poses.data() + (v - 1) * active.size() : active.data();
                    std::span<const V> line(p + i * k, k);
                    const auto &s = solids[v];
                    if (s.envelope(line, width, delta)) {
                        hit = true;
                        if (s.envelope(line.first(2), width))
                            root = true;
                    }
                    // A nonzero number of fibers lies completely beneath the
                    // surface with no crossing. Moving a deep fiber can reveal
                    // an artificial patch elsewhere, so track and exclude it.
                    if (submerged(s, line)) {
                        if (s.inside(line[1]) && s.inside(line[k / 2]) && s.inside(line.back())) {
                            state[index] = inside;
                            return;
                        }
                        for (int j = 1; j < k; j++)
                            if (s.inside(line[j])) {
                                auto shift = s.lift(line[j]) - line[j];
                                if (length(shift) > length(delta[j]))
                                    delta[j] = shift;
                                hit = true;
                            }
                    }
                }
                if (!hit)
                    return;
                if (turn == iterations) {
                    state[index] = root ? root_blocked : unresolved;
                    return;
                }
                bool changed = false;
                for (int j = 1; j < k; j++)
                    if (length(delta[j]) > 1e-9) {
                        auto &p = bundle.p[index * k + j];
                        p = p + delta[j];
                        changed = true;
                    }
                if (!changed) {
                    state[index] = root ? root_blocked : stalled;
                    return;
                }
                state[index] = projected;
                retry[i] = 1;
            },
            32);
        int count = 0;
        for (int i = 0; i < int(watch.size()); i++)
            if (retry[i])
                watch[count++] = watch[i];
        histories.push_back(count);
        watch.resize(count);
    }
    int kept = 0;
    for (int i = 0; i < n; i++)
        if (state[i] == pass || state[i] == projected) {
            if (i != kept) {
                std::copy_n(bundle.p.data() + i * k, k, bundle.p.data() + kept * k);
                bundle.width[kept] = bundle.width[i];
                bundle.tint[kept] = bundle.tint[i];
                if (!bundle.roughness.empty())
                    bundle.roughness[kept] = bundle.roughness[i];
            }
            kept++;
        }
    bundle.p.resize(kept * k);
    bundle.width.resize(kept);
    bundle.tint.resize(kept);
    if (!bundle.roughness.empty())
        bundle.roughness.resize(kept);
    auto count = [&](Action a) { return int(std::count(state.begin(), state.end(), a)); };
    std::printf("volume bundle %d kept %d of %d. projected %d, excluded inside %d blocked-root %d stalled %d "
                "unresolved %d, moved per pass",
                id, kept, n, count(projected), count(inside), count(root_blocked), count(stalled),
                count(unresolved));
    for (int n : histories)
        std::printf(" %d", n);
    std::printf("\n");
    std::fflush(stdout);
}
} // namespace hair
