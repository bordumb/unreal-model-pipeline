// Smooth root counts with the same equal-distance choices as the reference.
#include "comb.hpp"

#include "core/ordered_neighbors.hpp"
namespace hair {
// A root can appear repeatedly with different strand lengths. Changing the
// equal-distance cutoff changes counts and all subsequent random draws.
std::vector<std::array<int, 12>> neighbourhoods(const Points &roots) {
    require(roots.size() >= 12, "too few hair roots");
    geometry::OrderedNeighbors tree(roots, 16);
    std::vector<std::array<int, 12>> nn(roots.size());
    each(
        roots.size(), [&](int i) { tree.query(roots[i], nn[i]); }, 128);
    return nn;
}
} // namespace hair
