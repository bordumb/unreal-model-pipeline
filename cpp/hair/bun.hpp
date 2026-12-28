// Shape a measured tied bun without consuming any additional random draws.
#pragma once
#include "ground.hpp"
#include <span>

namespace hair {
// A coarse undercoat segment can exit and re-enter the silhouette between knots.
template <class OverWall> double supported_tip(std::span<const V> line, OverWall over_wall) {
    constexpr int subdivisions = 4;
    int last = int(line.size()) - 1;
    require(last > 0, "tip needs two samples");
    for (int sample = 0; sample <= last * subdivisions; ++sample) {
        int segment = std::min(sample / subdivisions, last - 1);
        double share = double(sample) / subdivisions - segment;
        auto p = line[segment] + (line[segment + 1] - line[segment]) * share;
        if (over_wall(p))
            return double(sample - 1) / subdivisions;
    }
    return last;
}
bool twisted_bun();
void refine_bun(Bundle &over, Bundle &core, Bundle &away, const Knot &knot);
} // namespace hair
